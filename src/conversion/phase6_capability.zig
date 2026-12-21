const std = @import("std");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase6_corpus = @import("phase6_corpus.zig");
const phase6_needles = @import("phase6_needles.zig");
const phase6_stats = @import("phase6_stats.zig");

pub const CAPABILITY_VERIFIER_VERSION: []const u8 = "phase6_cap_verifier_v2";
pub const DEFAULT_DEV_CAP_SEED: u64 = 2026_1218_0701;
pub const DEFAULT_HOLDOUT_CAP_SEED: u64 = 2026_1218_8803;
pub const TASKS_PER_CATEGORY: usize = 60;
pub const TOTAL_CAPABILITY_TASKS: usize = TASKS_PER_CATEGORY * CapabilityCategory.ALL.len; // 240

pub const CapabilityError = error{
    ProtectedHistoricalPath,
    ZeroTasks,
    SupportingFactInsideSinkBlock,
    SupportingFactInsideLocalWindow,
    ContextTooSmallForLongQa,
    NonFiniteLogits,
    CalibrationBandViolated,
};

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn gcdU64(a_in: u64, b_in: u64) u64 {
    var a = a_in;
    var b = b_in;
    while (b != 0) {
        const t = a % b;
        a = b;
        b = t;
    }
    return if (a == 0) 1 else a;
}

fn trimAsciiWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
}

pub const CapabilityCategory = enum(u8) {
    math,
    code_reasoning,
    instruction_following,
    long_grounded_qa,

    pub const ALL = [_]CapabilityCategory{
        .math,
        .code_reasoning,
        .instruction_following,
        .long_grounded_qa,
    };

    pub fn idx(self: CapabilityCategory) usize {
        return @intFromEnum(self);
    }
};

pub const ThinkingMode = enum(u8) {
    non_thinking,
    thinking_low,
    thinking_medium,

    pub fn parse(s: []const u8) ?ThinkingMode {
        if (std.mem.eql(u8, s, "non_thinking")) return .non_thinking;
        if (std.mem.eql(u8, s, "thinking_low")) return .thinking_low;
        if (std.mem.eql(u8, s, "thinking_medium")) return .thinking_medium;
        return null;
    }

    pub fn enableThinkingFlag(self: ThinkingMode) bool {
        return self != .non_thinking;
    }

    /// Official Qwen3.8 low-effort system instruction when `thinking_low` is selected.
    pub fn systemPrompt(self: ThinkingMode) ?[]const u8 {
        return switch (self) {
            .non_thinking => null,
            .thinking_low => "Reasoning effort is set to low. Keep your thinking brief and focused.",
            .thinking_medium => null,
        };
    }

    pub fn defaultBudgets(self: ThinkingMode) [CapabilityCategory.ALL.len]usize {
        return switch (self) {
            .non_thinking => .{ 640, 512, 384, 384 },
            .thinking_low => .{ 1536, 896, 1536, 1536 },
            .thinking_medium => .{ 2048, 1280, 1024, 2048 },
        };
    }
};

/// Lock v3 binding metadata exported by the Phase VI capability harness.
pub const CapabilityLockMetadata = struct {
    verifier_version: []const u8 = CAPABILITY_VERIFIER_VERSION,
    thinking_mode: ThinkingMode,
    presence_penalty_milli: u32,
    per_category_max_new_tokens: [CapabilityCategory.ALL.len]usize,
    stop_tokens: []const []const u8 = &.{ "<|im_end|>", "<|endoftext|>" },
    partition: phase6_corpus.Phase6Partition,
    seed: u64,
    task_set_sha256: [64]u8,
};

pub const ParseStatus = enum(u8) {
    ok,
    truncated_in_think,
    no_answer_tag,
    hedging_rejected,
    format_mismatch,
    wrong_value,
};

pub const VerifyResult = struct {
    passed: bool,
    status: ParseStatus,
    extracted_payload: []const u8 = "",
    thinking_chars: usize = 0,
    answer_chars: usize = 0,
};

// ============================================================================
// 1. Deterministic Greedy + Optional Presence Penalty Sampler (Native/Cand Parity)
// ============================================================================

/// Strictly deterministic greedy argmax with optional Qwen3.8 presence penalty.
/// Identical function is called for Native and Candidate so decoding protocol never diverges.
pub fn greedyArgmaxWithPresencePenalty(
    logits: []const f32,
    emitted_so_far: []const u32,
    presence_penalty_milli: u32,
) CapabilityError!u32 {
    if (logits.len == 0) return error.NonFiniteLogits;
    const pen: f32 = @as(f32, @floatFromInt(presence_penalty_milli)) / 1000.0;

    var best_idx: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |raw_v, i| {
        if (!std.math.isFinite(raw_v)) return error.NonFiniteLogits;
        var v = raw_v;
        if (pen > 0.0 and emitted_so_far.len > 0) {
            const tid: u32 = @intCast(i);
            for (emitted_so_far) |prev| {
                if (prev == tid) {
                    v -= pen;
                    break;
                }
            }
        }
        if (v > best_val) {
            best_val = v;
            best_idx = @intCast(i);
        }
    }
    return best_idx;
}

/// Formats a capability task using the official Qwen3.8 chat template (`formatQwen38ChatWithSpans`)
/// with identical `ThinkingMode` handling for Native and Candidate.
pub fn formatCapabilityPromptQwen38(
    allocator: std.mem.Allocator,
    user_prompt: []const u8,
    mode: ThinkingMode,
) !phase5_corpus.RenderedQwen38Chat {
    if (mode.systemPrompt()) |sys| {
        const turns = [_]phase5_corpus.ChatTurn{
            .{ .role = .system, .content = sys },
            .{ .role = .user, .content = user_prompt },
        };
        return try phase5_corpus.formatQwen38ChatWithSpans(allocator, &turns, .{
            .enable_thinking = mode.enableThinkingFlag(),
            .preserve_thinking = true,
            .add_generation_prompt = true,
        });
    } else {
        const turns = [_]phase5_corpus.ChatTurn{
            .{ .role = .user, .content = user_prompt },
        };
        return try phase5_corpus.formatQwen38ChatWithSpans(allocator, &turns, .{
            .enable_thinking = mode.enableThinkingFlag(),
            .preserve_thinking = true,
            .add_generation_prompt = true,
        });
    }
}

// ============================================================================
// 2. Hardened Deterministic CPU Verifier (`</think>`, Markdown, LaTeX, Anti-Hedging)
// ============================================================================

pub const PostThinkSplit = struct {
    truncated_in_think: bool,
    thinking_body: []const u8,
    final_body: []const u8,
};

/// Cleanly separates `<think>...</think>` reasoning from the final answer body.
/// Fails closed (`truncated_in_think = true`) if thinking opened without closing `</think>`,
/// preventing accidental answer extraction from unverified intermediate scratchpad text.
pub fn extractPostThink(raw: []const u8, expect_thinking: bool) PostThinkSplit {
    const close_tag = "</think>";
    const open_tag = "<think>";

    if (std.mem.lastIndexOf(u8, raw, close_tag)) |close_pos| {
        const think_part = raw[0..close_pos];
        const after = trimAsciiWs(raw[close_pos + close_tag.len ..]);
        return .{
            .truncated_in_think = false,
            .thinking_body = think_part,
            .final_body = after,
        };
    }

    if (expect_thinking or std.mem.indexOf(u8, raw, open_tag) != null) {
        return .{
            .truncated_in_think = true,
            .thinking_body = raw,
            .final_body = "",
        };
    }

    return .{
        .truncated_in_think = false,
        .thinking_body = "",
        .final_body = trimAsciiWs(raw),
    };
}

fn findLastCaseInsensitiveAscii(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0 or haystack.len < needle.len) return null;
    var i: usize = haystack.len - needle.len;
    while (true) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return i;
        if (i == 0) break;
        i -= 1;
    }
    return null;
}

/// Finds the LAST `ANSWER:` marker tolerating Markdown around `ANSWER` (`**ANSWER**:`,
/// `**ANSWER:**`, `` `ANSWER:` ``, `### ANSWER:`). Returns the raw answer line payload.
pub fn extractAnchoredAnswerPayload(final_body: []const u8) ?[]const u8 {
    // Search backward for "ANSWER" followed by optional Markdown wrappers and ':'.
    var search_end = final_body.len;
    while (search_end >= 6) {
        const pos = findLastCaseInsensitiveAscii(final_body[0..search_end], "ANSWER") orelse return null;
        // Require non-alphanumeric boundary before "ANSWER".
        const boundary_ok = (pos == 0) or !std.ascii.isAlphanumeric(final_body[pos - 1]);
        if (boundary_ok) {
            var p = pos + 6;
            while (p < final_body.len and (final_body[p] == '*' or final_body[p] == '_' or final_body[p] == '`' or final_body[p] == ' ')) : (p += 1) {}
            if (p < final_body.len and final_body[p] == ':') {
                p += 1;
                // Skip closing Markdown wrappers attached directly to `ANSWER:` (e.g. `**ANSWER:**`),
                // BEFORE skipping whitespace so value wrappers like `ANSWER: **14/24**` remain balanced!
                while (p < final_body.len and (final_body[p] == '*' or final_body[p] == '_' or final_body[p] == '`')) : (p += 1) {}
                while (p < final_body.len and (final_body[p] == ' ' or final_body[p] == '\t')) : (p += 1) {}
                const rest = final_body[p..];
                const line = if (std.mem.indexOfScalar(u8, rest, '\n')) |nl| trimAsciiWs(rest[0..nl]) else trimAsciiWs(rest);
                if (line.len > 0) return line;
                // Allow answer on the immediately following non-empty line.
                if (std.mem.indexOfScalar(u8, rest, '\n')) |nl| {
                    const next_part = trimAsciiWs(rest[nl + 1 ..]);
                    if (next_part.len > 0) {
                        return if (std.mem.indexOfScalar(u8, next_part, '\n')) |nl2| trimAsciiWs(next_part[0..nl2]) else next_part;
                    }
                }
            }
        }
        search_end = pos;
    }
    return null;
}

/// Strictly rejects multi-answer hedging phrases so models cannot game the parser by listing guesses.
pub fn containsHedging(payload: []const u8) bool {
    const lower_needles = [_][]const u8{
        " or ",
        "either ",
        "approximately",
        "approx",
        "maybe",
        "possibly",
        "roughly",
        "between ",
        " and ",
        "...",
    };
    for (lower_needles) |n| {
        if (findLastCaseInsensitiveAscii(payload, n) != null) return true;
    }
    if (std.mem.indexOfScalar(u8, payload, '~') != null) return true;
    if (std.mem.indexOf(u8, payload, "±") != null) return true;
    return false;
}

/// Peels symmetric Markdown/LaTeX wrappers (`**...**`, `` `...` ``, `$...$`, `$$...$$`,
/// `\(...\)`, `\[...\]`, `\boxed{...}`, `\text{...}`, quotes, single trailing period).
pub fn stripFormattingWrappers(raw: []const u8) []const u8 {
    var s = trimAsciiWs(raw);
    var iter: usize = 0;
    while (iter < 12) : (iter += 1) {
        const before = s;
        s = trimAsciiWs(s);
        if (s.len >= 2 and s[s.len - 1] == '.' and !std.ascii.isDigit(s[s.len - 1])) {
            // Strip single trailing sentence period (never strip decimal point inside a number).
            if (s.len >= 2 and s[s.len - 2] != '.') {
                s = trimAsciiWs(s[0 .. s.len - 1]);
            }
        }
        if (s.len >= 4 and std.mem.startsWith(u8, s, "**") and std.mem.endsWith(u8, s, "**")) {
            s = trimAsciiWs(s[2 .. s.len - 2]);
        } else if (s.len >= 4 and std.mem.startsWith(u8, s, "__") and std.mem.endsWith(u8, s, "__")) {
            s = trimAsciiWs(s[2 .. s.len - 2]);
        } else if (s.len >= 4 and std.mem.startsWith(u8, s, "$$") and std.mem.endsWith(u8, s, "$$")) {
            s = trimAsciiWs(s[2 .. s.len - 2]);
        } else if (s.len >= 4 and std.mem.startsWith(u8, s, "\\(") and std.mem.endsWith(u8, s, "\\)")) {
            s = trimAsciiWs(s[2 .. s.len - 2]);
        } else if (s.len >= 4 and std.mem.startsWith(u8, s, "\\[") and std.mem.endsWith(u8, s, "\\]")) {
            s = trimAsciiWs(s[2 .. s.len - 2]);
        } else if (s.len >= 2 and ((s[0] == '$' and s[s.len - 1] == '$') or
            (s[0] == '`' and s[s.len - 1] == '`') or
            (s[0] == '*' and s[s.len - 1] == '*') or
            (s[0] == '"' and s[s.len - 1] == '"') or
            (s[0] == '\'' and s[s.len - 1] == '\'')))
        {
            s = trimAsciiWs(s[1 .. s.len - 1]);
        } else if (s.len >= 8 and std.mem.startsWith(u8, s, "\\boxed{") and s[s.len - 1] == '}') {
            s = trimAsciiWs(s[7 .. s.len - 1]);
        } else if (s.len >= 7 and std.mem.startsWith(u8, s, "\\text{") and s[s.len - 1] == '}') {
            s = trimAsciiWs(s[6 .. s.len - 1]);
        }
        if (s.len == before.len and s.ptr == before.ptr) break;
    }
    return s;
}

pub const RationalVal = struct {
    num: i128,
    den: i128, // strictly > 0, reduced

    pub fn init(n: i128, d: i128) ?RationalVal {
        if (d == 0) return null;
        var num = n;
        var den = d;
        if (den < 0) {
            num = -num;
            den = -den;
        }
        const abs_n: u64 = if (num < 0) @intCast(-num) else @intCast(num);
        const abs_d: u64 = @intCast(den);
        const g: i128 = @intCast(gcdU64(abs_n, abs_d));
        return .{ .num = @divTrunc(num, g), .den = @divTrunc(den, g) };
    }

    pub fn eql(a: RationalVal, b: RationalVal) bool {
        return a.num == b.num and a.den == b.den;
    }
};

fn parseSignedIntCommas(s: []const u8) ?i128 {
    if (s.len == 0) return null;
    var i: usize = 0;
    var neg = false;
    if (s[i] == '-') {
        neg = true;
        i += 1;
    } else if (s[i] == '+') {
        i += 1;
    }
    if (i >= s.len) return null;
    var val: i128 = 0;
    var digits: usize = 0;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (c == ',') {
            if (digits == 0) return null;
            continue;
        }
        if (!std.ascii.isDigit(c)) return null;
        val = val * 10 + (c - '0');
        digits += 1;
        if (digits > 18) return null;
    }
    if (digits == 0) return null;
    return if (neg) -val else val;
}

/// Parses a single unambiguous integer or rational fraction (including `\frac{p}{q}`,
/// `\dfrac{p}{q}`, `\tfrac{p}{q}`, `-\frac{p}{q}`, or `1,234 credits`).
/// Strictly REJECTS multiple numbers (e.g. `42 or 43`, `42 / 99` when space-separated, `42 (43)`).
pub fn parseStrictRational(raw_payload: []const u8, allow_fraction: bool) ?RationalVal {
    if (containsHedging(raw_payload)) return null;
    var s = stripFormattingWrappers(raw_payload);
    if (s.len == 0) return null;

    // Optional single trailing alphabetic unit word (e.g. "123 credits", "45 dollars", "12%"):
    // reject if any extra digit or separator follows!
    if (std.mem.indexOfScalar(u8, s, ' ')) |sp| {
        const head = trimAsciiWs(s[0..sp]);
        const tail = trimAsciiWs(s[sp + 1 ..]);
        // Only allow a single pure-alphabetic unit token (e.g. "credits", "units", "meters").
        if (tail.len == 0) return null;
        for (tail) |c| {
            if (!std.ascii.isAlphabetic(c) and c != '%' and c != '-') return null;
        }
        s = stripFormattingWrappers(head);
    }

    // Optional leading currency symbol '$' (already peeled if symmetric $...$)
    if (s.len > 1 and s[0] == '$') s = s[1..];
    if (s.len > 1 and s[s.len - 1] == '%') s = s[0 .. s.len - 1];

    // LaTeX fraction: `[-]\frac{a}{b}`, `\dfrac{a}{b}`, `\tfrac{a}{b}`
    var neg_frac = false;
    var frac_s = s;
    if (frac_s.len > 1 and frac_s[0] == '-') {
        if (std.mem.startsWith(u8, frac_s[1..], "\\frac{") or
            std.mem.startsWith(u8, frac_s[1..], "\\dfrac{") or
            std.mem.startsWith(u8, frac_s[1..], "\\tfrac{"))
        {
            neg_frac = true;
            frac_s = frac_s[1..];
        }
    }
    const frac_prefix_len: usize = if (std.mem.startsWith(u8, frac_s, "\\frac{"))
        6
    else if (std.mem.startsWith(u8, frac_s, "\\dfrac{") or std.mem.startsWith(u8, frac_s, "\\tfrac{"))
        7
    else
        0;

    if (frac_prefix_len > 0) {
        if (!allow_fraction) return null;
        const close1 = std.mem.indexOfScalarPos(u8, frac_s, frac_prefix_len, '}') orelse return null;
        if (close1 + 2 >= frac_s.len or frac_s[close1 + 1] != '{' or frac_s[frac_s.len - 1] != '}') return null;
        const num_str = trimAsciiWs(frac_s[frac_prefix_len..close1]);
        const den_str = trimAsciiWs(frac_s[close1 + 2 .. frac_s.len - 1]);
        var n = parseSignedIntCommas(num_str) orelse return null;
        const d = parseSignedIntCommas(den_str) orelse return null;
        if (neg_frac) n = -n;
        return RationalVal.init(n, d);
    }

    // Plain slash fraction `p/q` (no spaces around `/` — rejects hedging like `42 / 99`!)
    if (std.mem.indexOfScalar(u8, s, '/')) |sl| {
        if (!allow_fraction) return null;
        if (std.mem.indexOfScalarPos(u8, s, sl + 1, '/') != null) return null;
        const n = parseSignedIntCommas(s[0..sl]) orelse return null;
        const d = parseSignedIntCommas(s[sl + 1 ..]) orelse return null;
        return RationalVal.init(n, d);
    }

    const int_v = parseSignedIntCommas(s) orelse return null;
    return RationalVal.init(int_v, 1);
}

pub fn verifyMathResponse(raw_output: []const u8, expected: RationalVal, allow_fraction: bool, expect_thinking: bool) VerifyResult {
    const split = extractPostThink(raw_output, expect_thinking);
    if (split.truncated_in_think) {
        return .{ .passed = false, .status = .truncated_in_think, .thinking_chars = split.thinking_body.len };
    }
    const payload = extractAnchoredAnswerPayload(split.final_body) orelse {
        return .{
            .passed = false,
            .status = .no_answer_tag,
            .thinking_chars = split.thinking_body.len,
            .answer_chars = split.final_body.len,
        };
    };
    if (containsHedging(payload)) {
        return .{
            .passed = false,
            .status = .hedging_rejected,
            .extracted_payload = payload,
            .thinking_chars = split.thinking_body.len,
            .answer_chars = split.final_body.len,
        };
    }
    const parsed = parseStrictRational(payload, allow_fraction) orelse {
        return .{
            .passed = false,
            .status = .format_mismatch,
            .extracted_payload = payload,
            .thinking_chars = split.thinking_body.len,
            .answer_chars = split.final_body.len,
        };
    };
    const ok = parsed.eql(expected);
    return .{
        .passed = ok,
        .status = if (ok) .ok else .wrong_value,
        .extracted_payload = payload,
        .thinking_chars = split.thinking_body.len,
        .answer_chars = split.final_body.len,
    };
}

fn normalizeCompactToken(buf: []u8, s: []const u8) []const u8 {
    var out_len: usize = 0;
    var prev_space = true;
    for (s) |c| {
        if (c == ' ' or c == '\t') {
            if (!prev_space and out_len < buf.len) {
                buf[out_len] = ' ';
                out_len += 1;
                prev_space = true;
            }
        } else if (out_len < buf.len) {
            buf[out_len] = std.ascii.toLower(c);
            out_len += 1;
            prev_space = false;
        }
    }
    if (out_len > 0 and buf[out_len - 1] == ' ') out_len -= 1;
    return buf[0..out_len];
}

pub fn verifyCodeResponse(raw_output: []const u8, expected_answer: []const u8, expect_thinking: bool) VerifyResult {
    const split = extractPostThink(raw_output, expect_thinking);
    if (split.truncated_in_think) {
        return .{ .passed = false, .status = .truncated_in_think, .thinking_chars = split.thinking_body.len };
    }
    const payload = extractAnchoredAnswerPayload(split.final_body) orelse {
        return .{
            .passed = false,
            .status = .no_answer_tag,
            .thinking_chars = split.thinking_body.len,
            .answer_chars = split.final_body.len,
        };
    };
    if (containsHedging(payload)) {
        return .{
            .passed = false,
            .status = .hedging_rejected,
            .extracted_payload = payload,
            .thinking_chars = split.thinking_body.len,
            .answer_chars = split.final_body.len,
        };
    }
    const cleaned = stripFormattingWrappers(payload);
    // Normalize LaTeX `\log` -> `log` for complexity answers like `$O(n \log n)$`
    var norm_pred_buf: [256]u8 = undefined;
    var scratch_buf: [256]u8 = undefined;
    const pred_untex = replaceLatexLog(&scratch_buf, cleaned);
    var norm_exp_buf: [256]u8 = undefined;
    const p_norm = normalizeCompactToken(&norm_pred_buf, pred_untex);
    const e_norm = normalizeCompactToken(&norm_exp_buf, expected_answer);

    const ok = std.mem.eql(u8, p_norm, e_norm);
    return .{
        .passed = ok,
        .status = if (ok) .ok else .wrong_value,
        .extracted_payload = cleaned,
        .thinking_chars = split.thinking_body.len,
        .answer_chars = split.final_body.len,
    };
}

fn replaceLatexLog(buf: []u8, s: []const u8) []const u8 {
    var out: usize = 0;
    var i: usize = 0;
    while (i < s.len and out < buf.len) {
        if (i + 4 <= s.len and std.mem.eql(u8, s[i .. i + 4], "\\log")) {
            for ("log") |c| {
                if (out < buf.len) {
                    buf[out] = c;
                    out += 1;
                }
            }
            i += 4;
        } else if (i + 5 <= s.len and std.mem.eql(u8, s[i .. i + 5], "\\cdot")) {
            buf[out] = '*';
            out += 1;
            i += 5;
        } else {
            buf[out] = s[i];
            out += 1;
            i += 1;
        }
    }
    return buf[0..out];
}

pub fn verifyGroundedQaResponse(raw_output: []const u8, expected_answer: []const u8, expect_thinking: bool) VerifyResult {
    return verifyCodeResponse(raw_output, expected_answer, expect_thinking);
}

/// Deterministic multi-constraint specification for `instruction_following` tasks (5–6 simultaneous constraints).
pub const InstructionConstraintSpec = struct {
    /// `0` = paragraph mode (no bullets allowed); `> 0` = exact number of non-empty `"- "` bullet lines.
    exact_bullet_count: usize = 0,
    /// Exact number of sentences ending with `.`, `!`, or `?` (`0` = unchecked).
    exact_sentence_count: usize = 0,
    /// Exact total cleaned word count excluding leading `"-"` bullet markers (`0` = unchecked).
    exact_word_count: usize = 0,
    /// Lowercase ASCII letter forbidden anywhere (case-insensitive) in the answer block (`0` = none).
    forbidden_letter: u8 = 0,
    /// Whole word forbidden anywhere (case-insensitive after punctuation strip; empty = none).
    forbidden_word: []const u8 = "",
    /// Required opening word (case-insensitive after punctuation strip; empty = unchecked).
    required_start_token: []const u8 = "",
    /// Required final word (case-insensitive after punctuation strip; empty = unchecked).
    required_end_token: []const u8 = "",
    /// Required ALL-CAPS whole word (strictly case-sensitive; empty = unchecked).
    required_uppercase_keyword: []const u8 = "",
    /// Minimum number of ALL-CAPS words (length >= 3) in the answer block.
    min_uppercase_words: usize = 0,
};

/// Extracts the full (possibly multi-line) answer block after the LAST `ANSWER:` marker.
pub fn extractAnchoredAnswerBlock(final_body: []const u8) ?[]const u8 {
    var search_end = final_body.len;
    while (search_end >= 6) {
        const pos = findLastCaseInsensitiveAscii(final_body[0..search_end], "ANSWER") orelse return null;
        const boundary_ok = (pos == 0) or !std.ascii.isAlphanumeric(final_body[pos - 1]);
        if (boundary_ok) {
            var p = pos + 6;
            while (p < final_body.len and (final_body[p] == '*' or final_body[p] == '_' or final_body[p] == '`' or final_body[p] == ' ')) : (p += 1) {}
            if (p < final_body.len and final_body[p] == ':') {
                p += 1;
                while (p < final_body.len and (final_body[p] == '*' or final_body[p] == '_' or final_body[p] == '`')) : (p += 1) {}
                var rest = trimAsciiWs(final_body[p..]);
                // Strip outer fenced code block if model wrapped the answer block in ```...```.
                if (std.mem.startsWith(u8, rest, "```") and std.mem.endsWith(u8, rest, "```") and rest.len >= 6) {
                    const inner_start = if (std.mem.indexOfScalarPos(u8, rest, 3, '\n')) |nl| nl + 1 else 3;
                    if (inner_start < rest.len - 3) {
                        rest = trimAsciiWs(rest[inner_start .. rest.len - 3]);
                    }
                }
                if (rest.len > 0) return rest;
            }
        }
        search_end = pos;
    }
    return null;
}

fn trimWordPunct(raw: []const u8) []const u8 {
    return std.mem.trim(u8, raw, ".,!?;:'\"()[]{}*`_~");
}

fn isAllCapsWord(word: []const u8) bool {
    if (word.len < 3) return false;
    var has_alpha = false;
    for (word) |c| {
        if (std.ascii.isAlphabetic(c)) {
            if (!std.ascii.isUpper(c)) return false;
            has_alpha = true;
        }
    }
    return has_alpha;
}

/// Strictly verifies all constraints in `InstructionConstraintSpec` after `</think>` and `ANSWER:`.
pub fn verifyInstructionFollowingResponse(
    raw_output: []const u8,
    spec: InstructionConstraintSpec,
    expect_thinking: bool,
) VerifyResult {
    const split = extractPostThink(raw_output, expect_thinking);
    if (split.truncated_in_think) {
        return .{ .passed = false, .status = .truncated_in_think, .thinking_chars = split.thinking_body.len };
    }
    const block = extractAnchoredAnswerBlock(split.final_body) orelse {
        return .{
            .passed = false,
            .status = .no_answer_tag,
            .thinking_chars = split.thinking_body.len,
            .answer_chars = split.final_body.len,
        };
    };

    // 1. Forbidden letter check (case-insensitive across the entire answer block).
    if (spec.forbidden_letter != 0) {
        const bad_lo = std.ascii.toLower(spec.forbidden_letter);
        for (block) |c| {
            if (std.ascii.toLower(c) == bad_lo) {
                return .{
                    .passed = false,
                    .status = .wrong_value,
                    .extracted_payload = block,
                    .thinking_chars = split.thinking_body.len,
                    .answer_chars = split.final_body.len,
                };
            }
        }
    }

    // 2. Line / bullet structure + word extraction + sentence counting.
    var bullet_lines: usize = 0;
    var word_count: usize = 0;
    var sentence_count: usize = 0;
    var uppercase_words: usize = 0;
    var saw_keyword = (spec.required_uppercase_keyword.len == 0);
    var first_word: []const u8 = "";
    var last_word: []const u8 = "";

    var line_it = std.mem.splitScalar(u8, block, '\n');
    while (line_it.next()) |raw_line| {
        const line = trimAsciiWs(raw_line);
        if (line.len == 0) continue;

        var content = line;
        if (spec.exact_bullet_count > 0) {
            if (!std.mem.startsWith(u8, line, "- ")) {
                return .{
                    .passed = false,
                    .status = .format_mismatch,
                    .extracted_payload = block,
                    .thinking_chars = split.thinking_body.len,
                    .answer_chars = split.final_body.len,
                };
            }
            bullet_lines += 1;
            content = trimAsciiWs(line[2..]);
        } else {
            if (std.mem.startsWith(u8, line, "- ") or std.mem.startsWith(u8, line, "* ")) {
                return .{
                    .passed = false,
                    .status = .format_mismatch,
                    .extracted_payload = block,
                    .thinking_chars = split.thinking_body.len,
                    .answer_chars = split.final_body.len,
                };
            }
        }

        // Count sentence-ending punctuation runs on this line.
        var in_term = false;
        for (content) |ch| {
            const is_term = (ch == '.' or ch == '!' or ch == '?');
            if (is_term and !in_term) {
                sentence_count += 1;
                in_term = true;
            } else if (!is_term) {
                in_term = false;
            }
        }

        // Tokenize words on this line.
        var tok_it = std.mem.tokenizeAny(u8, content, " \t\r");
        while (tok_it.next()) |raw_tok| {
            const w = trimWordPunct(raw_tok);
            if (w.len == 0) continue;
            if (spec.forbidden_word.len > 0 and std.ascii.eqlIgnoreCase(w, spec.forbidden_word)) {
                return .{
                    .passed = false,
                    .status = .wrong_value,
                    .extracted_payload = block,
                    .thinking_chars = split.thinking_body.len,
                    .answer_chars = split.final_body.len,
                };
            }
            if (word_count == 0) first_word = w;
            last_word = w;
            word_count += 1;
            if (isAllCapsWord(w)) uppercase_words += 1;
            if (!saw_keyword and std.mem.eql(u8, w, spec.required_uppercase_keyword)) {
                saw_keyword = true;
            }
        }
    }

    if (spec.exact_bullet_count > 0 and bullet_lines != spec.exact_bullet_count) {
        return .{ .passed = false, .status = .format_mismatch, .extracted_payload = block, .thinking_chars = split.thinking_body.len, .answer_chars = split.final_body.len };
    }
    if (spec.exact_sentence_count > 0 and sentence_count != spec.exact_sentence_count) {
        return .{ .passed = false, .status = .format_mismatch, .extracted_payload = block, .thinking_chars = split.thinking_body.len, .answer_chars = split.final_body.len };
    }
    if (spec.exact_word_count > 0 and word_count != spec.exact_word_count) {
        return .{ .passed = false, .status = .wrong_value, .extracted_payload = block, .thinking_chars = split.thinking_body.len, .answer_chars = split.final_body.len };
    }
    if (spec.required_start_token.len > 0 and !std.ascii.eqlIgnoreCase(first_word, spec.required_start_token)) {
        return .{ .passed = false, .status = .wrong_value, .extracted_payload = block, .thinking_chars = split.thinking_body.len, .answer_chars = split.final_body.len };
    }
    if (spec.required_end_token.len > 0 and !std.ascii.eqlIgnoreCase(last_word, spec.required_end_token)) {
        return .{ .passed = false, .status = .wrong_value, .extracted_payload = block, .thinking_chars = split.thinking_body.len, .answer_chars = split.final_body.len };
    }
    if (!saw_keyword or uppercase_words < spec.min_uppercase_words) {
        return .{ .passed = false, .status = .wrong_value, .extracted_payload = block, .thinking_chars = split.thinking_body.len, .answer_chars = split.final_body.len };
    }

    return .{
        .passed = true,
        .status = .ok,
        .extracted_payload = block,
        .thinking_chars = split.thinking_body.len,
        .answer_chars = split.final_body.len,
    };
}

// ============================================================================
// 3. Calibrated Task Suite Generator (Disjoint Dev/Holdout + 2K-8K Outside-W QA)
// ============================================================================

pub const GroundedEvidenceSpan = struct {
    start_tok: usize,
    end_tok: usize,
};

pub const Phase6CapabilityTask = struct {
    task_id: usize,
    category: CapabilityCategory,
    subfamily: []const u8,
    prompt: []u8,
    expected_answer: []u8,
    expected_rational: ?RationalVal = null,
    allow_fraction: bool = false,
    if_constraints: ?InstructionConstraintSpec = null,
    max_new_tokens: usize,
    /// For `long_grounded_qa`: verified prompt token length & supporting-fact spans
    /// proving every supporting fact lies strictly outside `W=512` and outside sink block `0`.
    verified_prompt_tokens: usize = 0,
    evidence_spans: []GroundedEvidenceSpan = &.{},

    pub fn deinit(self: *Phase6CapabilityTask, allocator: std.mem.Allocator) void {
        allocator.free(self.prompt);
        allocator.free(self.expected_answer);
        if (self.evidence_spans.len > 0) allocator.free(self.evidence_spans);
    }
};

pub const CapabilitySuiteConfig = struct {
    partition: phase6_corpus.Phase6Partition = .dev,
    seed: u64 = DEFAULT_DEV_CAP_SEED,
    thinking_mode: ThinkingMode = .thinking_low,
    presence_penalty_milli: u32 = 0,
    tasks_per_category: usize = TASKS_PER_CATEGORY,
    /// Target prompt length in tokens for upgraded `long_grounded_qa` (4K-6K default, strictly > 4*W).
    long_qa_prompt_tokens: usize = 4608,
    swa_window: usize = 512,
    block_size: usize = 16,
    pinned_sink_blocks: usize = 1,
};

pub const Phase6CapabilitySuite = struct {
    tasks: []Phase6CapabilityTask,
    lock_meta: CapabilityLockMetadata,

    pub fn deinit(self: *Phase6CapabilitySuite, allocator: std.mem.Allocator) void {
        for (self.tasks) |*t| t.deinit(allocator);
        allocator.free(self.tasks);
    }
};

fn buildLongGroundedQaPrompt(
    allocator: std.mem.Allocator,
    encoder: phase6_needles.TextEncoder,
    seed: u64,
    partition: phase6_corpus.Phase6Partition,
    sub_idx: usize,
    item_idx: usize,
    target_tokens: usize,
    swa_window: usize,
    block_size: usize,
    pinned_sink_blocks: usize,
) !struct {
    prompt: []u8,
    expected: []u8,
    expected_rational: ?RationalVal,
    total_tokens: usize,
    spans: []GroundedEvidenceSpan,
} {
    if (target_tokens < swa_window + 16 * block_size) return error.ContextTooSmallForLongQa;

    const st = splitMix64(seed ^ (@as(u64, @intFromEnum(partition)) *% 0x9e3779b97f4a7c15) ^ (@as(u64, sub_idx) *% 997) ^ item_idx);
    var tag_buf: [14]u8 = undefined;
    var mid_a_buf: [14]u8 = undefined;
    var mid_b_buf: [14]u8 = undefined;
    var ans_buf: [14]u8 = undefined;
    var bogus_buf: [14]u8 = undefined;
    var decoy1_buf: [14]u8 = undefined;
    var decoy2_buf: [14]u8 = undefined;
    var decoy3_buf: [14]u8 = undefined;
    var dmid_buf: [14]u8 = undefined;

    const tag = phase6_needles.generateOpaqueNonce(&tag_buf, seed ^ 0x5141, partition, target_tokens, item_idx, 1);
    const mid_a = phase6_needles.generateOpaqueNonce(&mid_a_buf, seed ^ 0x5141, partition, target_tokens, item_idx, 2);
    const mid_b = phase6_needles.generateOpaqueNonce(&mid_b_buf, seed ^ 0x5141, partition, target_tokens, item_idx, 3);
    const ans_code = phase6_needles.generateOpaqueNonce(&ans_buf, seed ^ 0x5141, partition, target_tokens, item_idx, 4);
    const bogus_code = phase6_needles.generateOpaqueNonce(&bogus_buf, seed ^ 0x5141, partition, target_tokens, item_idx, 5);
    const decoy_tag1 = phase6_needles.mutateNearDuplicateKey(&decoy1_buf, tag, st ^ 0x111);
    const decoy_tag2 = phase6_needles.mutateNearDuplicateKey(&decoy2_buf, tag, st ^ 0x222);
    const decoy_tag3 = phase6_needles.mutateNearDuplicateKey(&decoy3_buf, tag, st ^ 0x333);
    const decoy_mid = phase6_needles.mutateNearDuplicateKey(&dmid_buf, mid_a, st ^ 0x444);

    const header = try std.fmt.allocPrint(
        allocator,
        "Operational Archive Dossier #{d} (Partition={s}). Contains multiple similarly named entities, draft memos, and ratified amendments. Read every section carefully and match exact IDs.\n\n",
        .{ item_idx + 1, @tagName(partition) },
    );
    defer allocator.free(header);

    var fact1: []u8 = undefined;
    var fact2: []u8 = undefined;
    var fact3: []u8 = undefined;
    var decoy1: []u8 = undefined;
    var decoy2: []u8 = undefined;
    var decoy3: []u8 = undefined;
    var question: []u8 = undefined;
    var expected: []u8 = undefined;
    var exp_rat: ?RationalVal = null;

    switch (sub_idx % 4) {
        0 => { // 3-fact policy net quota with percentage expansion, node-scaled deduction & decoys
            const base_cap: i64 = @intCast((12 + (st % 16)) * 20); // exact multiple of 20 (240..540)
            const pct_choices = [_]i64{ 15, 20, 25, 30 };
            const pct: i64 = pct_choices[@intCast((st >> 6) % pct_choices.len)];
            const pct_bonus = @divExact(base_cap * pct, 100);
            const init_nodes: i64 = @intCast(5 + ((st >> 10) % 9));
            const add_nodes: i64 = @intCast(3 + ((st >> 14) % 7));
            const ded_per_node: i64 = @intCast(4 + ((st >> 18) % 6)); // strictly keeps net quota positive (>= 78 GB/day)
            const ans = base_cap + pct_bonus - (init_nodes + add_nodes) * ded_per_node;
            fact1 = try std.fmt.allocPrint(allocator, "\n[SECTION 2 - RATIFIED POLICY {s}] Baseline daily quota is {d} GB/day across {d} initial active nodes.\n", .{ tag, base_cap, init_nodes });
            decoy1 = try std.fmt.allocPrint(allocator, "\n[SECTION 3 - RATIFIED POLICY {s}] Baseline daily quota is {d} GB/day across {d} initial active nodes (separate division).\n[SECTION 4 - DRAFT MEMO {s} - NOT RATIFIED] Proposed baseline {d} GB/day was rejected by review board.\n", .{ decoy_tag1, base_cap + 100, init_nodes + 4, tag, base_cap + 240 });
            fact2 = try std.fmt.allocPrint(allocator, "\n[SECTION 6 - RATIFIED AMENDMENT {s}] Seasonal expansion increases Policy {s} baseline quota by {d}% and adds {d} additional active nodes.\n", .{ tag, tag, pct, add_nodes });
            decoy2 = try std.fmt.allocPrint(allocator, "\n[SECTION 8 - RATIFIED AMENDMENT {s}] Seasonal expansion increases Policy {s} baseline quota by {d}% and adds {d} active nodes.\n", .{ decoy_tag2, decoy_tag2, pct + 10, add_nodes + 3 });
            fact3 = try std.fmt.allocPrint(allocator, "\n[SECTION 11 - COMPLIANCE DIRECTIVE {s}] Mandatory conservation deducts {d} GB/day per total active node (initial + additional) from Policy {s}.\n", .{ tag, ded_per_node, tag });
            decoy3 = try std.fmt.allocPrint(allocator, "\n[SECTION 14 - COMPLIANCE DIRECTIVE {s}] Mandatory conservation deducts {d} GB/day per active node from Policy {s} (other IDs unaffected).\n", .{ decoy_tag3, ded_per_node + 4, decoy_tag3 });
            question = try std.fmt.allocPrint(allocator, "\nBased ONLY on ratified entries for exact Policy {s} (ignoring drafts and other IDs), compute its net daily quota in GB/day: baseline + seasonal percentage increase - (total active nodes * per-node deduction). End with exactly one line: ANSWER: <integer>\n", .{tag});
            expected = try std.fmt.allocPrint(allocator, "{d}", .{ans});
            exp_rat = RationalVal.init(ans, 1);
        },
        1 => { // 3-hop chain attribution with near-duplicate relays & revoked/standby keys
            fact1 = try std.fmt.allocPrint(allocator, "\n[DISPATCH LOG - ACTIVE] Unit {s} is routed through Relay Sector {s} (active assignment).\n", .{ tag, mid_a });
            decoy1 = try std.fmt.allocPrint(allocator, "\n[DISPATCH LOG - ACTIVE] Unit {s} is routed through Relay Sector {s}.\n[DISPATCH LOG - REVOKED] Unit {s} previously used Relay Sector {s} (revoked prior quarter).\n", .{ decoy_tag1, decoy_mid, tag, bogus_code });
            fact2 = try std.fmt.allocPrint(allocator, "\n[SECTOR REGISTRY - ACTIVE] Relay Sector {s} authenticates against Vault Cluster {s}.\n", .{ mid_a, mid_b });
            decoy2 = try std.fmt.allocPrint(allocator, "\n[SECTOR REGISTRY - ACTIVE] Relay Sector {s} authenticates against Vault Cluster {s}.\n[VAULT NOTICE - STANDBY INACTIVE] Vault Cluster {s} holds inactive standby key {s}.\n", .{ decoy_mid, bogus_code, mid_b, bogus_code });
            fact3 = try std.fmt.allocPrint(allocator, "\n[VAULT KEYRING - PRODUCTION] Vault Cluster {s} active production sign-off key is {s}.\n", .{ mid_b, ans_code });
            decoy3 = try std.fmt.allocPrint(allocator, "\n[VAULT KEYRING - PRODUCTION] Vault Cluster {s} active production sign-off key is {s}.\n", .{ decoy_tag3, decoy_tag2 });
            question = try std.fmt.allocPrint(allocator, "\nFollowing ONLY active (non-revoked, non-standby) chain links for exact Unit {s} -> Relay Sector -> Vault Cluster, what is the active production sign-off key? End with exactly one line: ANSWER: <key>\n", .{tag});
            expected = try allocator.dupe(u8, ans_code);
        },
        2 => { // 4-value rank-order synthesis across 3 distant sections amid 6 near-duplicate & superseded decoys
            const v1: i64 = @intCast(140 + (st % 170));
            const v2: i64 = @intCast(160 + ((st >> 8) % 180));
            const v3: i64 = @intCast(130 + ((st >> 16) % 190));
            const v4: i64 = @intCast(150 + ((st >> 24) % 160));
            var sorted4 = [4]i64{ v1, v2, v3, v4 };
            std.mem.sort(i64, &sorted4, {}, std.sort.asc(i64));
            const ans = sorted4[2] - sorted4[0]; // 2nd-largest minus smallest
            fact1 = try std.fmt.allocPrint(allocator, "\n[TELEMETRY LOG A - REGION {s} RATIFIED] Sensor Alpha recorded ratified load {d} MW.\n", .{ tag, v1 });
            decoy1 = try std.fmt.allocPrint(allocator, "\n[TELEMETRY LOG A - REGION {s} RATIFIED] Sensor Alpha recorded ratified load {d} MW.\n[TELEMETRY LOG A - REGION {s} SUPERSEDED] Uncalibrated sensor reading {d} MW was voided.\n", .{ decoy_tag1, v1 + 95, tag, v1 + 210 });
            fact2 = try std.fmt.allocPrint(allocator, "\n[TELEMETRY LOG B - REGION {s} RATIFIED] Sensor Beta recorded ratified load {d} MW.\n", .{ tag, v2 });
            decoy2 = try std.fmt.allocPrint(allocator, "\n[TELEMETRY LOG B - REGION {s} RATIFIED] Sensor Beta recorded ratified load {d} MW.\n[TELEMETRY LOG B - REGION {s} DRAFT] Provisional reading {d} MW was discarded.\n", .{ decoy_tag2, v2 + 83, tag, v2 - 75 });
            fact3 = try std.fmt.allocPrint(allocator, "\n[TELEMETRY LOG C - REGION {s} RATIFIED] Sensor Gamma recorded ratified load {d} MW and Sensor Delta recorded ratified load {d} MW.\n", .{ tag, v3, v4 });
            decoy3 = try std.fmt.allocPrint(allocator, "\n[TELEMETRY LOG C - REGION {s} RATIFIED] Sensor Gamma recorded {d} MW and Sensor Delta recorded {d} MW (different region).\n", .{ decoy_tag3, v3 + 64, v4 + 51 });
            question = try std.fmt.allocPrint(allocator, "\nFor exact Region {s} ONLY, collect its 4 ratified sensor loads (Alpha, Beta, Gamma, Delta — ignoring superseded/draft entries and other regions). Compute (second-largest load minus smallest load) in MW. End with exactly one line: ANSWER: <integer>\n", .{tag});
            expected = try std.fmt.allocPrint(allocator, "{d}", .{ans});
            exp_rat = RationalVal.init(ans, 1);
        },
        else => { // 3-section weighted node expenditure minus valid rebate + 10% surcharge amid decoys
            const units1: i64 = @intCast(11 + (st % 15));
            const r1: i64 = @intCast(19 + ((st >> 6) % 14));
            const units2: i64 = @intCast(7 + ((st >> 12) % 13));
            const r2: i64 = @intCast(27 + ((st >> 18) % 15));
            const raw_sub = units1 * r1 + units2 * r2;
            const reb_base: i64 = @intCast(40 + ((st >> 24) % 50));
            const rem10: i64 = @mod(raw_sub - reb_base, 10);
            const reb = reb_base + rem10; // guarantees (raw_sub - reb) is exact multiple of 10!
            const net_pre_tax = raw_sub - reb;
            const ans = @divExact(net_pre_tax * 11, 10); // +10% exact surcharge
            fact1 = try std.fmt.allocPrint(allocator, "\n[ALLOCATION LEDGER 1 - PROJECT {s}] Provisioned {d} primary nodes billed at {d} credits/node.\n", .{ tag, units1, r1 });
            decoy1 = try std.fmt.allocPrint(allocator, "\n[ALLOCATION LEDGER 1 - PROJECT {s}] Provisioned {d} primary nodes billed at {d} credits/node.\n[DRAFT ESTIMATE - PROJECT {s}] Unapproved bid listed 99 primary nodes at 15 credits/node.\n", .{ decoy_tag1, units1 + 4, r1 + 3, tag });
            fact2 = try std.fmt.allocPrint(allocator, "\n[ALLOCATION LEDGER 2 - PROJECT {s}] Provisioned {d} auxiliary nodes billed at {d} credits/node.\n", .{ tag, units2, r2 });
            decoy2 = try std.fmt.allocPrint(allocator, "\n[ALLOCATION LEDGER 2 - PROJECT {s}] Provisioned {d} auxiliary nodes billed at {d} credits/node.\n[EXPIRED VOUCHER - PROJECT {s}] Prior 120-credit voucher expired before billing cycle.\n", .{ decoy_tag2, units2 + 3, r2 + 2, tag });
            fact3 = try std.fmt.allocPrint(allocator, "\n[BILLING SETTLEMENT - PROJECT {s}] Valid active rebate deducts {d} credits from combined node cost, after which a 10% infrastructure surcharge applies to the post-rebate subtotal.\n", .{ tag, reb });
            decoy3 = try std.fmt.allocPrint(allocator, "\n[BILLING SETTLEMENT - PROJECT {s}] Valid active rebate deducts {d} credits with a 20% surcharge.\n", .{ decoy_tag3, reb + 20 });
            question = try std.fmt.allocPrint(allocator, "\nFor exact Project {s} ONLY, compute the final billing total in credits: ((primary cost + auxiliary cost - valid active rebate) * 1.10), ignoring drafts, expired vouchers, and other projects. End with exactly one line: ANSWER: <integer>\n", .{tag});
            expected = try std.fmt.allocPrint(allocator, "{d}", .{ans});
            exp_rat = RationalVal.init(ans, 1);
        },
    }
    defer allocator.free(fact1);
    defer allocator.free(fact2);
    defer allocator.free(fact3);
    defer allocator.free(decoy1);
    defer allocator.free(decoy2);
    defer allocator.free(decoy3);
    defer allocator.free(question);
    errdefer allocator.free(expected);

    var body: std.ArrayList(u8) = .empty;
    errdefer body.deinit(allocator);

    try body.appendSlice(allocator, header);
    // Clear pinned sink block `0` (>= (pinned_sink_blocks + 3) * B tokens before fact1).
    var para_id: usize = 0;
    const f1_target = @max((pinned_sink_blocks + 3) * block_size, (target_tokens * 14) / 100);
    while (true) {
        const cur_toks = try encoder.encodeNoSpecial(allocator, body.items);
        const cur_len = cur_toks.len;
        allocator.free(cur_toks);
        if (cur_len >= f1_target) break;
        const line = try std.fmt.allocPrint(
            allocator,
            "Archive Entry {d}.{d}: Routine telemetry inspection across subsystem node {d} completed within nominal latency bounds with zero checksum mismatches.\n",
            .{ item_idx, para_id, (st +% para_id *% 37) % 997 },
        );
        defer allocator.free(line);
        try body.appendSlice(allocator, line);
        para_id += 1;
    }

    const f1_start_toks = try encoder.encodeNoSpecial(allocator, body.items);
    const f1_start = f1_start_toks.len;
    allocator.free(f1_start_toks);
    try body.appendSlice(allocator, fact1);
    const f1_end_toks = try encoder.encodeNoSpecial(allocator, body.items);
    const f1_end = f1_end_toks.len;
    allocator.free(f1_end_toks);

    // Plant decoy1 between fact1 and fact2.
    try body.appendSlice(allocator, decoy1);

    const f2_target = (target_tokens * 42) / 100;
    while (true) {
        const cur_toks = try encoder.encodeNoSpecial(allocator, body.items);
        const cur_len = cur_toks.len;
        allocator.free(cur_toks);
        if (cur_len >= f2_target) break;
        const line = try std.fmt.allocPrint(
            allocator,
            "Maintenance Record {d}-{d}: Thermal calibration drift measured {d} millidegrees on rack {d}; scheduled firmware review deferred to cycle {d}.\n",
            .{ item_idx, para_id, (st +% para_id *% 53) % 400, (st +% para_id *% 19) % 64, 10 + (para_id % 90) },
        );
        defer allocator.free(line);
        try body.appendSlice(allocator, line);
        para_id += 1;
    }

    const f2_start_toks = try encoder.encodeNoSpecial(allocator, body.items);
    const f2_start = f2_start_toks.len;
    allocator.free(f2_start_toks);
    try body.appendSlice(allocator, fact2);
    const f2_end_toks = try encoder.encodeNoSpecial(allocator, body.items);
    const f2_end = f2_end_toks.len;
    allocator.free(f2_end_toks);

    // Plant decoy2 between fact2 and fact3.
    try body.appendSlice(allocator, decoy2);

    const f3_target = (target_tokens * 66) / 100;
    while (true) {
        const cur_toks = try encoder.encodeNoSpecial(allocator, body.items);
        const cur_len = cur_toks.len;
        allocator.free(cur_toks);
        if (cur_len >= f3_target) break;
        const line = try std.fmt.allocPrint(
            allocator,
            "Operations Digest {d}/{d}: Replicated shard checksum verified on cluster {d} with {d} archived segments under retention tier {d}.\n",
            .{ item_idx, para_id, (st +% para_id *% 41) % 128, 120 + ((st +% para_id *% 23) % 700), 1 + (para_id % 4) },
        );
        defer allocator.free(line);
        try body.appendSlice(allocator, line);
        para_id += 1;
    }

    const f3_start_toks = try encoder.encodeNoSpecial(allocator, body.items);
    const f3_start = f3_start_toks.len;
    allocator.free(f3_start_toks);
    try body.appendSlice(allocator, fact3);
    const f3_end_toks = try encoder.encodeNoSpecial(allocator, body.items);
    const f3_end = f3_end_toks.len;
    allocator.free(f3_end_toks);

    // Tail filler strictly pushing fact1, fact2, AND fact3 outside the final `swa_window + 5*B` tokens,
    // while embedding decoy3 inside the local tail as a near-duplicate recency distractor!
    const q_toks = try encoder.encodeNoSpecial(allocator, question);
    const q_len = q_toks.len;
    allocator.free(q_toks);
    const d3_toks = try encoder.encodeNoSpecial(allocator, decoy3);
    const d3_len = d3_toks.len;
    allocator.free(d3_toks);
    const tail_min_total = @max(target_tokens, f3_end + swa_window + 5 * block_size + q_len);

    var placed_decoy3 = false;
    while (true) {
        const cur_toks = try encoder.encodeNoSpecial(allocator, body.items);
        const cur_len = cur_toks.len;
        allocator.free(cur_toks);
        if (!placed_decoy3 and cur_len + d3_len + q_len + 128 >= tail_min_total) {
            try body.appendSlice(allocator, decoy3);
            placed_decoy3 = true;
            continue;
        }
        if (cur_len + q_len >= tail_min_total) break;
        const line = try std.fmt.allocPrint(
            allocator,
            "Post-Audit Log {d}/{d}: Replicated snapshot digest verified on replica {d} with {d} blocks archived cleanly under storage policy.\n",
            .{ item_idx, para_id, (st +% para_id *% 29) % 128, 200 + ((st +% para_id *% 17) % 800) },
        );
        defer allocator.free(line);
        try body.appendSlice(allocator, line);
        para_id += 1;
    }
    if (!placed_decoy3) try body.appendSlice(allocator, decoy3);

    try body.appendSlice(allocator, question);
    const final_toks = try encoder.encodeNoSpecial(allocator, body.items);
    const total_tokens = final_toks.len;
    allocator.free(final_toks);

    // Strictly enforce outside-sink, outside-local-W, AND outside decode gap `G_t` (with >=1 block chat margin)!
    const min_ok = (pinned_sink_blocks + 1) * block_size;
    if (f1_start < min_ok or f2_start < min_ok or f3_start < min_ok) return error.SupportingFactInsideSinkBlock;
    const elig_blocks = phase6_needles.eligibleRecallBlockCount((total_tokens - 1) / block_size, block_size, swa_window);
    const max_ok_excl = @min(total_tokens -| swa_window, elig_blocks * block_size) -| block_size;
    if (f1_end >= max_ok_excl or f2_end >= max_ok_excl or f3_end >= max_ok_excl) {
        return error.SupportingFactInsideLocalWindow;
    }

    const spans = try allocator.alloc(GroundedEvidenceSpan, 3);
    spans[0] = .{ .start_tok = f1_start, .end_tok = f1_end };
    spans[1] = .{ .start_tok = f2_start, .end_tok = f2_end };
    spans[2] = .{ .start_tok = f3_start, .end_tok = f3_end };

    return .{
        .prompt = try body.toOwnedSlice(allocator),
        .expected = expected,
        .expected_rational = exp_rat,
        .total_tokens = total_tokens,
        .spans = spans,
    };
}

/// Builds the full calibrated Phase VI capability suite (`4 * tasks_per_category` tasks)
/// with strictly disjoint `dev` vs `holdout` seeds/templates and Lock v3 metadata.
pub fn generatePhase6CapabilitySuite(
    allocator: std.mem.Allocator,
    encoder: phase6_needles.TextEncoder,
    cfg: CapabilitySuiteConfig,
) !Phase6CapabilitySuite {
    if (cfg.tasks_per_category == 0) return error.ZeroTasks;
    const budgets = cfg.thinking_mode.defaultBudgets();
    const total = cfg.tasks_per_category * CapabilityCategory.ALL.len;

    const tasks = try allocator.alloc(Phase6CapabilityTask, total);
    var t_init: usize = 0;
    errdefer {
        for (tasks[0..t_init]) |*t| t.deinit(allocator);
        allocator.free(tasks);
    }

    var suite_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    suite_hasher.update(CAPABILITY_VERIFIER_VERSION);
    suite_hasher.update(@tagName(cfg.partition));
    suite_hasher.update(@tagName(cfg.thinking_mode));

    var idx: usize = 0;

    // 1. Math (6 calibrated multi-step subfamilies: 3x3 linear system, 3-modulus CRT,
    //    inclusion-exclusion, 2-stage conditional probability, signed recurrence, Fermat modular power)
    for (0..cfg.tasks_per_category) |i| {
        const sub = i % 6;
        const st = splitMix64(cfg.seed ^ (@as(u64, @intFromEnum(cfg.partition)) *% 0x11111) ^ (i *% 131 + 1));
        var prompt: []u8 = undefined;
        var expected: []u8 = undefined;
        var rat: RationalVal = undefined;
        var allow_frac = false;
        var sub_name: []const u8 = undefined;

        switch (sub) {
            0 => {
                sub_name = "linear_system_3x3";
                const x: i64 = @as(i64, @intCast(st % 19)) - 7;
                const y: i64 = @as(i64, @intCast((st >> 6) % 19)) - 6;
                const z: i64 = @as(i64, @intCast((st >> 12) % 17)) - 5;
                // Invertible 3x3 integer matrix:
                // [ a1  3  -1 ]
                // [  3 -2  c2 ]  det = a1*(-6 - 4*c2) - 3*(9 - c2) - 1*(12 + 2) = -6*a1 - 4*a1*c2 - 27 + 3*c2 - 14
                // [  1  4   3 ]  For a1 in {2,3,4}, c2 in {2,3,4}: det is strictly <= -63 != 0!
                const a1: i64 = @intCast(2 + ((st >> 18) % 3));
                const c2: i64 = @intCast(2 + ((st >> 22) % 3));
                const r1 = a1 * x + 3 * y - z;
                const r2 = 3 * x - 2 * y + c2 * z;
                const r3 = x + 4 * y + 3 * z;
                const ans = 5 * x - 3 * y + 2 * z;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Solve the integer linear system:\n  {d}x + 3y - z = {d}\n  3x - 2y + {d}z = {d}\n  x + 4y + 3z = {d}\nCompute 5x - 3y + 2z.\nEnd your response with exactly one line: ANSWER: <integer>",
                    .{ a1, r1, c2, r2, r3 },
                );
                expected = try std.fmt.allocPrint(allocator, "{d}", .{ans});
                rat = RationalVal.init(ans, 1).?;
            },
            1 => {
                sub_name = "crt_3mod_system";
                const triples = [_][3]u64{
                    .{ 5, 11, 13 },
                    .{ 7, 11, 13 },
                    .{ 5, 11, 17 },
                    .{ 7, 13, 17 },
                };
                const trp = triples[@intCast(st % triples.len)];
                const m1 = trp[0];
                const m2 = trp[1];
                const m3 = trp[2];
                const prod = m1 * m2 * m3;
                const r1 = 1 + ((st >> 4) % (m1 - 1));
                const r2 = 1 + ((st >> 10) % (m2 - 1));
                const r3 = 1 + ((st >> 16) % (m3 - 1));
                const min_n: u64 = 150 + ((st >> 24) % 100);
                var sol: u64 = min_n;
                while (sol < min_n + prod) : (sol += 1) {
                    if (sol % m1 == r1 and sol % m2 == r2 and sol % m3 == r3) break;
                }
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Find the smallest integer n >= {d} satisfying:\n  n = {d} (mod {d})\n  n = {d} (mod {d})\n  n = {d} (mod {d})\nEnd your response with exactly one line: ANSWER: <integer>",
                    .{ min_n, r1, m1, r2, m2, r3, m3 },
                );
                expected = try std.fmt.allocPrint(allocator, "{d}", .{sol});
                rat = RationalVal.init(@intCast(sol), 1).?;
            },
            2 => {
                sub_name = "combinatorics_incl_excl";
                const sets = [_][4]u64{
                    .{ 6, 10, 15, 4 },
                    .{ 4, 6, 9, 5 },
                    .{ 6, 8, 12, 5 },
                    .{ 8, 10, 12, 7 },
                };
                const s4 = sets[@intCast(st % sets.len)];
                const a = s4[0];
                const b = s4[1];
                const c = s4[2];
                const d = s4[3];
                const lim: u64 = 420 + ((st >> 6) % 450);
                var cnt: u64 = 0;
                for (1..lim + 1) |v| {
                    if ((v % a == 0 or v % b == 0 or v % c == 0) and (v % d != 0)) cnt += 1;
                }
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "How many integers from 1 to {d} (inclusive) are divisible by at least one of {d}, {d}, or {d}, AND are NOT divisible by {d}?\nEnd your response with exactly one line: ANSWER: <integer>",
                    .{ lim, a, b, c, d },
                );
                expected = try std.fmt.allocPrint(allocator, "{d}", .{cnt});
                rat = RationalVal.init(@intCast(cnt), 1).?;
            },
            3 => {
                sub_name = "exact_rational_2stage";
                const r1: u64 = 3 + (st % 5);
                const b1: u64 = 3 + ((st >> 6) % 5);
                const r2: u64 = 4 + ((st >> 12) % 5);
                const b2: u64 = 4 + ((st >> 18) % 5);
                const t1 = r1 + b1;
                const t2 = r2 + b2;
                // Move 1 random ball from Box A -> Box B, then draw 2 without replacement from Box B:
                const num = r1 * (r2 + 1) * r2 + b1 * r2 * (r2 - 1);
                const den = t1 * (t2 + 1) * t2;
                rat = RationalVal.init(@intCast(num), @intCast(den)).?;
                allow_frac = true;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Box A contains {d} red and {d} blue tokens. Box B contains {d} red and {d} blue tokens. First, one token is chosen uniformly at random from Box A and transferred into Box B. Next, two tokens are drawn without replacement from Box B. What is the exact probability that both tokens drawn from Box B are red, as a reduced fraction p/q?\nEnd your response with exactly one line: ANSWER: <p/q>",
                    .{ r1, b1, r2, b2 },
                );
                expected = try std.fmt.allocPrint(allocator, "{d}/{d}", .{ rat.num, rat.den });
            },
            4 => {
                sub_name = "signed_recurrence_a8";
                const a0: i64 = @as(i64, @intCast(st % 7)) - 2;
                const a1: i64 = @as(i64, @intCast((st >> 6) % 7)) - 1;
                var p2 = a0;
                var p1 = a1;
                var cur: i64 = 0;
                for (2..9) |n_step| {
                    cur = 2 * p1 - 3 * p2 + @as(i64, @intCast(n_step));
                    p2 = p1;
                    p1 = cur;
                }
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "A sequence satisfies a_0 = {d}, a_1 = {d}, and a_n = 2*a_{{n-1}} - 3*a_{{n-2}} + n for n >= 2. Compute a_8.\nEnd your response with exactly one line: ANSWER: <integer>",
                    .{ a0, a1 },
                );
                expected = try std.fmt.allocPrint(allocator, "{d}", .{cur});
                rat = RationalVal.init(cur, 1).?;
            },
            else => {
                sub_name = "fermat_mod_power";
                const primes = [_]u64{ 29, 31, 37, 41, 43, 47 };
                const m = primes[@intCast(st % primes.len)];
                const base: u64 = 5 + ((st >> 6) % 11);
                const exp_v: u64 = 53 + ((st >> 12) % 41);
                const shift: u64 = 7 + ((st >> 20) % 19);
                var acc: u64 = 1;
                for (0..exp_v) |_| acc = (acc * base) % m;
                const ans = (acc + shift) % m;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Compute ({d}^{d} + {d}) mod {d} (where {d} is prime).\nEnd your response with exactly one line: ANSWER: <integer>",
                    .{ base, exp_v, shift, m, m },
                );
                expected = try std.fmt.allocPrint(allocator, "{d}", .{ans});
                rat = RationalVal.init(@intCast(ans), 1).?;
            },
        }

        suite_hasher.update(prompt);
        suite_hasher.update(expected);
        tasks[idx] = .{
            .task_id = idx,
            .category = .math,
            .subfamily = sub_name,
            .prompt = prompt,
            .expected_answer = expected,
            .expected_rational = rat,
            .allow_fraction = allow_frac,
            .max_new_tokens = budgets[CapabilityCategory.math.idx()],
        };
        idx += 1;
        t_init += 1;
    }

    // 2. Code Reasoning (6 subfamilies: zig_loop, c_bitwise, py_transform, sql_agg, bug_line, complexity)
    for (0..cfg.tasks_per_category) |i| {
        const sub = i % 6;
        const st = splitMix64(cfg.seed ^ (@as(u64, @intFromEnum(cfg.partition)) *% 0x22222) ^ (i *% 149 + 7));
        var prompt: []u8 = undefined;
        var expected: []u8 = undefined;
        var sub_name: []const u8 = undefined;

        switch (sub) {
            0 => {
                sub_name = "zig_loop_trace";
                const n: u64 = 5 + (st % 5);
                const k: u64 = 2 + ((st >> 8) % 4);
                var acc: u64 = 1;
                for (0..n) |step| {
                    if (step % 2 == 0) acc += step * k else acc += step + 1;
                }
                prompt = try std.fmt.allocPrint(allocator, "Trace this Zig snippet:\n```zig\nvar acc: usize = 1;\nfor (0..{d}) |s| {{\n    if (s % 2 == 0) acc += s * {d} else acc += s + 1;\n}}\n```\nWhat is the final value of `acc`? End with exactly one line: ANSWER: <integer>", .{ n, k });
                expected = try std.fmt.allocPrint(allocator, "{d}", .{acc});
            },
            1 => {
                sub_name = "c_bitwise_trace";
                const x0: u32 = @intCast(11 + (st % 20));
                const m: u32 = @intCast(5 + ((st >> 8) % 9));
                const r1 = (x0 << 2) ^ m;
                const r2 = (r1 >> 1) + (x0 & 7);
                prompt = try std.fmt.allocPrint(allocator, "Evaluate in unsigned 32-bit C arithmetic:\n```c\nuint32_t x = {d};\nuint32_t r = (x << 2) ^ {d};\nuint32_t out = (r >> 1) + (x & 7);\n```\nWhat is `out` in decimal? End with exactly one line: ANSWER: <integer>", .{ x0, m });
                expected = try std.fmt.allocPrint(allocator, "{d}", .{r2});
            },
            2 => {
                sub_name = "python_list_trace";
                const a: i64 = @intCast(3 + (st % 6));
                const b: i64 = @intCast(4 + ((st >> 8) % 7));
                const c: i64 = @intCast(2 + ((st >> 16) % 5));
                const out = (a * 2) + (b * 2) + (c * 2) - b;
                prompt = try std.fmt.allocPrint(allocator, "Trace this Python code:\n```python\nxs = [{d}, {d}, {d}]\nres = sum(v * 2 for v in xs) - xs[1]\n```\nWhat is `res`? End with exactly one line: ANSWER: <integer>", .{ a, b, c });
                expected = try std.fmt.allocPrint(allocator, "{d}", .{out});
            },
            3 => {
                sub_name = "sql_having_sum";
                const v1: u64 = 10 + (st % 15);
                const v2: u64 = 18 + ((st >> 8) % 15);
                const v3: u64 = 5 + ((st >> 16) % 8);
                prompt = try std.fmt.allocPrint(allocator, "Table `jobs(team, cost)` has rows: ('A', {d}), ('A', {d}), ('B', {d}).\nQuery: `SELECT SUM(cost) FROM jobs WHERE team = 'A' HAVING SUM(cost) > 20;`\nWhat single integer is returned? End with exactly one line: ANSWER: <integer>", .{ v1, v2, v3 });
                expected = try std.fmt.allocPrint(allocator, "{d}", .{v1 + v2});
            },
            4 => {
                sub_name = "bug_line_off_by_one";
                prompt = try std.fmt.allocPrint(allocator, "Find the 1-based line number of the out-of-bounds bug:\n1: fn sumAll(xs: []const u32) u32 {{\n2:     var total: u32 = 0;\n3:     var i: usize = 0;\n4:     while (i <= xs.len) : (i += 1) {{\n5:         total += xs[i];\n6:     }}\n7:     return total;\n8: }}\nEnd with exactly one line: ANSWER: LINE <number>", .{});
                expected = try allocator.dupe(u8, "LINE 4");
            },
            else => {
                sub_name = "complexity_nlogn";
                prompt = try std.fmt.allocPrint(allocator, "An algorithm splits an array of size n into 2 halves, recursively solves both halves, and performs an O(n) linear scan to merge. What is its tight worst-case time complexity?\nEnd with exactly one line: ANSWER: <Big-O>", .{});
                expected = try allocator.dupe(u8, "O(n log n)");
            },
        }

        suite_hasher.update(prompt);
        suite_hasher.update(expected);
        tasks[idx] = .{
            .task_id = idx,
            .category = .code_reasoning,
            .subfamily = sub_name,
            .prompt = prompt,
            .expected_answer = expected,
            .max_new_tokens = budgets[CapabilityCategory.code_reasoning.idx()],
        };
        idx += 1;
        t_init += 1;
    }

    // 3. Instruction Following (6 non-lipogram multi-constraint verifiable subfamilies: 5–6 simultaneous
    //    structural constraints with forbidden whole word — zero character-by-character <think> loops!)
    const if_starts = [_][]const u8{ "Bright", "Calm", "Cold", "Swift", "Bold", "Warm" };
    const if_ends = [_][]const u8{ "gold", "dusk", "rock", "wind", "dawn", "frost" };
    const if_keywords = [_][]const u8{ "PRISM", "QUARTZ", "ORBIT", "SIGNAL", "MATRIX", "CARBON", "COBALT", "BEACON", "SUMMIT", "VECTOR" };
    const if_banned_words = [_][]const u8{ "the", "and", "with", "from", "that", "into" };
    const if_topics = [_][]const u8{
        "a coastal lighthouse at dusk",
        "a mountain observatory in winter",
        "an ocean research ship",
        "a botanical glass conservatory",
        "a desert solar station",
        "a deep canyon expedition",
    };

    for (0..cfg.tasks_per_category) |i| {
        const sub = i % 6;
        const st = splitMix64(cfg.seed ^ (@as(u64, @intFromEnum(cfg.partition)) *% 0x33333) ^ (i *% 167 + 13));
        const start_tok = if_starts[@intCast((st >> 4) % if_starts.len)];
        const end_tok = if_ends[@intCast((st >> 9) % if_ends.len)];
        const kw = if_keywords[@intCast((st >> 14) % if_keywords.len)];
        const banned_w = if_banned_words[@intCast((sub + @as(usize, @intCast(st % if_banned_words.len))) % if_banned_words.len)];
        const topic = if_topics[@intCast((st >> 19) % if_topics.len)];

        var spec: InstructionConstraintSpec = .{
            .forbidden_letter = 0,
            .forbidden_word = banned_w,
            .required_start_token = start_tok,
            .required_end_token = end_tok,
            .required_uppercase_keyword = kw,
            .min_uppercase_words = 3,
        };
        var prompt: []u8 = undefined;
        var sub_name: []const u8 = undefined;

        switch (sub) {
            0 => {
                sub_name = "bullet3_noword_3uc";
                spec.exact_bullet_count = 3;
                spec.exact_sentence_count = 3;
                spec.min_uppercase_words = 3;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Write a brief note about {s} obeying ALL 6 constraints after `ANSWER:`:\n1. Exactly 3 bullet lines, each starting with `- ` and containing 1 brief sentence (3 sentences total).\n2. Do NOT use the whole word `{s}` (any capitalization) anywhere in your answer.\n3. The very first word of bullet 1 must be `{s}`.\n4. The very last word of bullet 3 must be `{s}` (before the final period).\n5. Include the exact ALL-CAPS word `{s}`.\n6. Include at least 3 ALL-CAPS words of 3+ letters (counting `{s}`).\nPut your final output immediately after `ANSWER:` on the next line.",
                    .{ topic, banned_w, start_tok, end_tok, kw, kw },
                );
            },
            1 => {
                sub_name = "para3_noword_3uc";
                spec.exact_bullet_count = 0;
                spec.exact_sentence_count = 3;
                spec.min_uppercase_words = 3;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Write a brief single paragraph (no bullet lists) about {s} obeying ALL 6 constraints after `ANSWER:`:\n1. Exactly 3 brief sentences (each ending with `.`, `!`, or `?`).\n2. Do NOT use the whole word `{s}` (any capitalization) anywhere in your answer.\n3. Start with the exact word `{s}`.\n4. End with the exact word `{s}` (before the final punctuation).\n5. Include the exact ALL-CAPS word `{s}`.\n6. Include at least 3 ALL-CAPS words of 3+ letters (counting `{s}`).\nOutput `ANSWER:` followed by your paragraph.",
                    .{ topic, banned_w, start_tok, end_tok, kw, kw },
                );
            },
            2 => {
                sub_name = "bullet4_noword_4uc";
                spec.exact_bullet_count = 4;
                spec.exact_sentence_count = 4;
                spec.min_uppercase_words = 4;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Write a brief field log about {s} obeying ALL 6 constraints after `ANSWER:`:\n1. Exactly 4 bullet lines, each starting with `- ` and containing 1 brief sentence (4 sentences total).\n2. Do NOT use the whole word `{s}` (any capitalization) anywhere in your answer.\n3. The first word of bullet 1 must be `{s}`.\n4. The final word of bullet 4 must be `{s}`.\n5. Include the exact ALL-CAPS keyword `{s}`.\n6. Include at least 4 ALL-CAPS words of 3+ letters (counting `{s}`).\nOutput `ANSWER:` followed by the 4 bullet lines.",
                    .{ topic, banned_w, start_tok, end_tok, kw, kw },
                );
            },
            3 => {
                sub_name = "para2_noword_3uc";
                spec.exact_bullet_count = 0;
                spec.exact_sentence_count = 2;
                spec.min_uppercase_words = 3;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Write a brief summary about {s} (no bullet lists) obeying ALL 6 constraints after `ANSWER:`:\n1. Exactly 2 brief sentences.\n2. Do NOT use the whole word `{s}` (any capitalization) anywhere in your answer.\n3. First word must be `{s}`.\n4. Final word must be `{s}` (before final punctuation).\n5. Include the exact ALL-CAPS word `{s}`.\n6. Include at least 3 ALL-CAPS words (each 3+ letters, including `{s}`).\nOutput `ANSWER:` followed by your 2 sentences.",
                    .{ topic, banned_w, start_tok, end_tok, kw, kw },
                );
            },
            4 => {
                sub_name = "bullet3_noword_4uc";
                spec.exact_bullet_count = 3;
                spec.exact_sentence_count = 3;
                spec.min_uppercase_words = 4;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Write a brief report about {s} obeying ALL 6 constraints after `ANSWER:`:\n1. Exactly 3 bullet lines starting with `- `, each containing 1 brief sentence (3 sentences total).\n2. Do NOT use the whole word `{s}` (any capitalization) anywhere in your answer.\n3. First word of bullet 1 must be `{s}`.\n4. Last word of bullet 3 must be `{s}`.\n5. Include the exact ALL-CAPS word `{s}`.\n6. Include at least 4 ALL-CAPS words of 3+ letters.\nOutput `ANSWER:` followed by the 3 bullets.",
                    .{ topic, banned_w, start_tok, end_tok, kw },
                );
            },
            else => {
                sub_name = "para4_noword_4uc";
                spec.exact_bullet_count = 0;
                spec.exact_sentence_count = 4;
                spec.min_uppercase_words = 4;
                prompt = try std.fmt.allocPrint(
                    allocator,
                    "Write a brief dispatch about {s} (no bullets) obeying ALL 6 constraints after `ANSWER:`:\n1. Exactly 4 brief sentences.\n2. Do NOT use the whole word `{s}` (any capitalization) anywhere in your answer.\n3. Begin with `{s}`.\n4. End with `{s}`.\n5. Include the exact ALL-CAPS word `{s}`.\n6. Include at least 4 ALL-CAPS words of 3+ letters.\nOutput `ANSWER:` followed by your 4 sentences.",
                    .{ topic, banned_w, start_tok, end_tok, kw },
                );
            },
        }

        const expected = try std.fmt.allocPrint(
            allocator,
            "bullets={d};sents={d};words={d};noword={s};start={s};end={s};kw={s};min_uc={d}",
            .{
                spec.exact_bullet_count,
                spec.exact_sentence_count,
                spec.exact_word_count,
                spec.forbidden_word,
                spec.required_start_token,
                spec.required_end_token,
                spec.required_uppercase_keyword,
                spec.min_uppercase_words,
            },
        );
        suite_hasher.update(prompt);
        suite_hasher.update(expected);
        tasks[idx] = .{
            .task_id = idx,
            .category = .instruction_following,
            .subfamily = sub_name,
            .prompt = prompt,
            .expected_answer = expected,
            .if_constraints = spec,
            .max_new_tokens = budgets[CapabilityCategory.instruction_following.idx()],
        };
        idx += 1;
        t_init += 1;
    }

    // 4. Upgraded Long-Context Grounded QA (4K-6K tokens, 3 supporting facts strictly outside W=512 + near-duplicate distractors!)
    for (0..cfg.tasks_per_category) |i| {
        const sub = i % 4;
        const built = try buildLongGroundedQaPrompt(
            allocator,
            encoder,
            cfg.seed,
            cfg.partition,
            sub,
            i,
            cfg.long_qa_prompt_tokens,
            cfg.swa_window,
            cfg.block_size,
            cfg.pinned_sink_blocks,
        );
        const sub_name: []const u8 = switch (sub) {
            0 => "long_3fact_policy_net_quota",
            1 => "long_3hop_chain_token",
            2 => "long_3section_net_audit",
            else => "long_3section_weighted_rebate",
        };
        suite_hasher.update(built.prompt);
        suite_hasher.update(built.expected);
        tasks[idx] = .{
            .task_id = idx,
            .category = .long_grounded_qa,
            .subfamily = sub_name,
            .prompt = built.prompt,
            .expected_answer = built.expected,
            .expected_rational = built.expected_rational,
            .max_new_tokens = budgets[CapabilityCategory.long_grounded_qa.idx()],
            .verified_prompt_tokens = built.total_tokens,
            .evidence_spans = built.spans,
        };
        idx += 1;
        t_init += 1;
    }

    var dig: [32]u8 = undefined;
    suite_hasher.final(&dig);

    return .{
        .tasks = tasks,
        .lock_meta = .{
            .verifier_version = CAPABILITY_VERIFIER_VERSION,
            .thinking_mode = cfg.thinking_mode,
            .presence_penalty_milli = cfg.presence_penalty_milli,
            .per_category_max_new_tokens = budgets,
            .partition = cfg.partition,
            .seed = cfg.seed,
            .task_set_sha256 = phase4_corpus.digestToHex(dig),
        },
    };
}

// ============================================================================
// 4. Native-Only Dev Calibration Band Gate (25% - 90% Non-Saturated Band)
// ============================================================================

pub const StopReason = enum(u8) {
    eos,
    im_end,
    budget_truncated,
    truncated_in_think,

    pub fn name(self: StopReason) []const u8 {
        return switch (self) {
            .eos => "eos",
            .im_end => "im_end",
            .budget_truncated => "budget_truncated",
            .truncated_in_think => "truncated_in_think",
        };
    }
};

pub fn classifyStopReason(
    hit_im_end: bool,
    hit_eos: bool,
    truncated_at_budget: bool,
    status: ParseStatus,
) StopReason {
    if (status == .truncated_in_think) return .truncated_in_think;
    if (truncated_at_budget) return .budget_truncated;
    if (hit_im_end) return .im_end;
    if (hit_eos) return .eos;
    return .budget_truncated;
}

pub const StopReasonCounts = struct {
    eos: usize = 0,
    im_end: usize = 0,
    budget_truncated: usize = 0,
    truncated_in_think: usize = 0,
};

pub fn countStopReasons(outcomes: []const TaskRunTelemetry) StopReasonCounts {
    var c = StopReasonCounts{};
    for (outcomes) |oc| {
        switch (oc.stop_reason) {
            .eos => c.eos += 1,
            .im_end => c.im_end += 1,
            .budget_truncated => c.budget_truncated += 1,
            .truncated_in_think => c.truncated_in_think += 1,
        }
    }
    return c;
}

pub const TaskRunTelemetry = struct {
    task_id: usize,
    category: CapabilityCategory,
    passed: bool,
    status: ParseStatus,
    thinking_tokens: usize,
    answer_tokens: usize,
    total_emitted_tokens: usize,
    hit_stop_token: bool,
    truncated_at_budget: bool,
    stop_reason: StopReason = .eos,
};

pub const CategoryBandSummary = struct {
    category: CapabilityCategory,
    total: usize,
    passed: usize,
    accuracy: f64,
    truncated_count: usize,
    truncation_rate: f64,
    floor_trapped: bool,
    ceiling_trapped: bool,
    truncation_excessive: bool,
    in_band: bool,
};

pub const CalibrationBandReport = struct {
    per_category: [CapabilityCategory.ALL.len]CategoryBandSummary,
    all_categories_in_band: bool,
};

pub const CalibrationBandThresholds = struct {
    min_accuracy: f64 = 0.25,
    max_accuracy: f64 = 0.90,
    max_truncation_rate: f64 = 0.10,
};

/// Evaluates Native-only dev capability outcomes against Phase VI's non-saturated band `[25%, 90%]`
/// and truncation cap `<= 10%`, failing closed on floor/ceiling traps before locking.
pub fn evaluateNativeCalibrationBand(
    outcomes: []const TaskRunTelemetry,
    thresh: CalibrationBandThresholds,
) CalibrationBandReport {
    var totals: [CapabilityCategory.ALL.len]usize = @splat(0);
    var passes: [CapabilityCategory.ALL.len]usize = @splat(0);
    var truncs: [CapabilityCategory.ALL.len]usize = @splat(0);

    for (outcomes) |oc| {
        const ci = oc.category.idx();
        totals[ci] += 1;
        if (oc.passed) passes[ci] += 1;
        if (oc.truncated_at_budget or oc.status == .truncated_in_think) truncs[ci] += 1;
    }

    var per_cat: [CapabilityCategory.ALL.len]CategoryBandSummary = undefined;
    var all_ok = true;
    for (CapabilityCategory.ALL) |cat| {
        const ci = cat.idx();
        const tot = totals[ci];
        const acc = if (tot > 0) @as(f64, @floatFromInt(passes[ci])) / @as(f64, @floatFromInt(tot)) else 0.0;
        const tr_rate = if (tot > 0) @as(f64, @floatFromInt(truncs[ci])) / @as(f64, @floatFromInt(tot)) else 0.0;
        const floor_trap = (tot == 0) or (acc < thresh.min_accuracy);
        const ceil_trap = (tot > 0) and (acc > thresh.max_accuracy);
        const trunc_bad = tr_rate > thresh.max_truncation_rate;
        const ok = !floor_trap and !ceil_trap and !trunc_bad;
        if (!ok) all_ok = false;

        per_cat[ci] = .{
            .category = cat,
            .total = tot,
            .passed = passes[ci],
            .accuracy = acc,
            .truncated_count = truncs[ci],
            .truncation_rate = tr_rate,
            .floor_trapped = floor_trap,
            .ceiling_trapped = ceil_trap,
            .truncation_excessive = trunc_bad,
            .in_band = ok,
        };
    }

    return .{
        .per_category = per_cat,
        .all_categories_in_band = all_ok,
    };
}

// ============================================================================
// 5. Metadata-Only JSONL Ledger Formatter (Zero Raw Prompts or Model Responses)
// ============================================================================

pub const CapabilityLedgerRecordMeta = struct {
    partition: []const u8,
    thinking_mode: []const u8,
    task_set_sha256: []const u8,
    presence_penalty_milli: u32,
    long_qa_prompt_tokens: usize,
    model_role: []const u8,
    is_native: bool,
    router_mode: []const u8,
    cache_policy: []const u8,
    kv_precision: []const u8,
    swa_window: u32,
    recall_k: u32,
    group_q: u32,
    prefill_route_q: u32,
    sticky_beta: f32,
    xlayer_alpha: f32,
    native_prefill_chunk: usize,
    budget_multiplier: u32 = 1,
    p7_sdpa_opt_stage: u8 = 0,
    p7_fast_prefill: bool = false,
    p6_bg_expand_budget: u32 = 0,
    p6_decode_router_refresh: u32 = 1,
};

/// Formats one metadata-only JSONL record for `phase6_capability` (hashes, config, per-category
/// accuracy/truncation/in_band, Clopper-Pearson 95% CI, binary `'0'`/`'1'` pass masks, and optional
/// paired McNemar/Newcombe statistics — ZERO raw text, prompts, or responses).
pub fn formatCapabilityLedgerLineJson(
    allocator: std.mem.Allocator,
    meta: CapabilityLedgerRecordMeta,
    outcomes: []const TaskRunTelemetry,
    native_outcomes_opt: ?[]const TaskRunTelemetry,
) ![]u8 {
    if (outcomes.len == 0) return error.ZeroTasks;
    const band = evaluateNativeCalibrationBand(outcomes, .{});

    var total_pass: usize = 0;
    var total_trunc: usize = 0;
    for (outcomes) |oc| {
        if (oc.passed) total_pass += 1;
        if (oc.truncated_at_budget or oc.status == .truncated_in_think) total_trunc += 1;
    }
    const cp = try phase6_stats.clopperPearson95Ci(total_pass, outcomes.len);
    const trunc_rate = @as(f64, @floatFromInt(total_trunc)) / @as(f64, @floatFromInt(outcomes.len));

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    try buf.print(
        allocator,
        "{{\"record_type\":\"phase6_capability\",\"verifier_version\":\"{s}\",\"partition\":\"{s}\",\"thinking_mode\":\"{s}\",\"task_set_sha256\":\"{s}\",\"presence_penalty_milli\":{d},\"long_qa_prompt_tokens\":{d},\"model_role\":\"{s}\",\"is_native\":{},\"router_mode\":\"{s}\",\"cache_policy\":\"{s}\",\"kv_precision\":\"{s}\"",
        .{
            CAPABILITY_VERIFIER_VERSION,
            meta.partition,
            meta.thinking_mode,
            meta.task_set_sha256,
            meta.presence_penalty_milli,
            meta.long_qa_prompt_tokens,
            meta.model_role,
            meta.is_native,
            meta.router_mode,
            meta.cache_policy,
            meta.kv_precision,
        },
    );
    try buf.print(
        allocator,
        ",\"swa_window\":{d},\"recall_k\":{d},\"group_q\":{d},\"prefill_route_q\":{d},\"sticky_beta\":{d:.4},\"xlayer_alpha\":{d:.4},\"native_prefill_chunk\":{d},\"num_tasks\":{d},\"passed\":{d},\"accuracy\":{d:.6},\"cp95_lo\":{d:.6},\"cp95_hi\":{d:.6},\"truncated\":{d},\"truncation_rate\":{d:.6},\"all_in_band\":{}",
        .{
            meta.swa_window,
            meta.recall_k,
            meta.group_q,
            meta.prefill_route_q,
            meta.sticky_beta,
            meta.xlayer_alpha,
            meta.native_prefill_chunk,
            outcomes.len,
            total_pass,
            cp.rate,
            cp.ci_lo,
            cp.ci_hi,
            total_trunc,
            trunc_rate,
            band.all_categories_in_band,
        },
    );

    try buf.appendSlice(allocator, ",\"per_category\":{");
    for (band.per_category, 0..) |cb, ci| {
        if (ci > 0) try buf.append(allocator, ',');
        try buf.print(
            allocator,
            "\"{s}\":{{\"passed\":{d},\"total\":{d},\"accuracy\":{d:.6},\"truncated\":{d},\"truncation_rate\":{d:.6},\"in_band\":{},\"floor_trapped\":{},\"ceiling_trapped\":{},\"truncation_excessive\":{}}}",
            .{
                @tagName(cb.category),
                cb.passed,
                cb.total,
                cb.accuracy,
                cb.truncated_count,
                cb.truncation_rate,
                cb.in_band,
                cb.floor_trapped,
                cb.ceiling_trapped,
                cb.truncation_excessive,
            },
        );
    }
    try buf.appendSlice(allocator, "},\"pass_mask\":\"");
    for (outcomes) |oc| try buf.append(allocator, if (oc.passed) '1' else '0');
    try buf.append(allocator, '"');

    const sc = countStopReasons(outcomes);
    try buf.print(
        allocator,
        ",\"budget_multiplier\":{d},\"p7_sdpa_opt_stage\":{d},\"p7_fast_prefill\":{},\"p6_bg_expand_budget\":{d},\"p6_decode_router_refresh\":{d},\"stop_reason_counts\":{{\"eos\":{d},\"im_end\":{d},\"budget_truncated\":{d},\"truncated_in_think\":{d}}},\"stop_reasons\":[",
        .{
            meta.budget_multiplier,
            meta.p7_sdpa_opt_stage,
            meta.p7_fast_prefill,
            meta.p6_bg_expand_budget,
            meta.p6_decode_router_refresh,
            sc.eos,
            sc.im_end,
            sc.budget_truncated,
            sc.truncated_in_think,
        },
    );
    for (outcomes, 0..) |oc, oi| {
        try buf.print(allocator, "{s}\"{s}\"", .{ if (oi > 0) "," else "", oc.stop_reason.name() });
    }
    try buf.append(allocator, ']');

    if (native_outcomes_opt) |nat_oc| {
        if (nat_oc.len == outcomes.len) {
            var n11: usize = 0;
            var n10: usize = 0;
            var n01: usize = 0;
            var n00: usize = 0;
            for (nat_oc, outcomes) |nt, ct| {
                if (nt.passed and ct.passed) {
                    n11 += 1;
                } else if (nt.passed and !ct.passed) {
                    n10 += 1;
                } else if (!nt.passed and ct.passed) {
                    n01 += 1;
                } else {
                    n00 += 1;
                }
            }
            const mc = phase6_stats.exactMcNemarTest(n01, n10);
            const nc = try phase6_stats.newcombePairedDiff95Ci(n11, n01, n10, n00);
            try buf.print(
                allocator,
                ",\"paired\":{{\"n11\":{d},\"n10\":{d},\"n01\":{d},\"n00\":{d},\"diff_pp\":{d:.4},\"nc95_lo_pp\":{d:.4},\"nc95_hi_pp\":{d:.4},\"nc_one_sided_95_lo_pp\":{d:.4},\"mcnemar_p_two_sided\":{d:.6}}}",
                .{ n11, n10, n01, n00, nc.diff_pp, nc.ci95_lo_pp, nc.ci95_hi_pp, nc.one_sided_95_lo_pp, mc.p_value_two_sided },
            );
            try buf.appendSlice(allocator, ",\"native_pass_mask\":\"");
            for (nat_oc) |nt| try buf.append(allocator, if (nt.passed) '1' else '0');
            try buf.append(allocator, '"');
            const nsc = countStopReasons(nat_oc);
            try buf.print(
                allocator,
                ",\"native_stop_reason_counts\":{{\"eos\":{d},\"im_end\":{d},\"budget_truncated\":{d},\"truncated_in_think\":{d}}},\"native_stop_reasons\":[",
                .{ nsc.eos, nsc.im_end, nsc.budget_truncated, nsc.truncated_in_think },
            );
            for (nat_oc, 0..) |nt, ni| {
                try buf.print(allocator, "{s}\"{s}\"", .{ if (ni > 0) "," else "", nt.stop_reason.name() });
            }
            try buf.append(allocator, ']');
        }
    }

    try buf.append(allocator, '}');
    return try buf.toOwnedSlice(allocator);
}
