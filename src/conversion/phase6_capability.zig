const std = @import("std");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase6_corpus = @import("phase6_corpus.zig");
const phase6_needles = @import("phase6_needles.zig");

pub const CAPABILITY_VERIFIER_VERSION: []const u8 = "phase6_cap_verifier_v1";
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
            .non_thinking => .{ 640, 512, 256, 192 },
            .thinking_low => .{ 1024, 896, 512, 512 },
            .thinking_medium => .{ 1536, 1280, 768, 768 },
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
    /// Target prompt length in tokens for upgraded `long_grounded_qa` (2K-8K, strictly > 4*W).
    long_qa_prompt_tokens: usize = 3072,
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
    total_tokens: usize,
    spans: []GroundedEvidenceSpan,
} {
    if (target_tokens < swa_window + 12 * block_size) return error.ContextTooSmallForLongQa;

    const st = splitMix64(seed ^ (@as(u64, @intFromEnum(partition)) *% 0x9e3779b97f4a7c15) ^ (@as(u64, sub_idx) *% 997) ^ item_idx);
    var tag_buf: [14]u8 = undefined;
    var code_buf: [14]u8 = undefined;
    var decoy_buf: [14]u8 = undefined;
    const tag = phase6_needles.generateOpaqueNonce(&tag_buf, seed ^ 0x5141, partition, target_tokens, item_idx, 1);
    const ans_code = phase6_needles.generateOpaqueNonce(&code_buf, seed ^ 0x5141, partition, target_tokens, item_idx, 2);
    const decoy_code = phase6_needles.generateOpaqueNonce(&decoy_buf, seed ^ 0x5141, partition, target_tokens, item_idx, 3);

    const header = try std.fmt.allocPrint(
        allocator,
        "Operational Archive Dossier #{d} (Partition={s}). Read all sections carefully before answering.\n\n",
        .{ item_idx + 1, @tagName(partition) },
    );
    defer allocator.free(header);

    var fact1: []u8 = undefined;
    var fact2: []u8 = undefined;
    var question: []u8 = undefined;
    var expected: []u8 = undefined;

    switch (sub_idx % 4) {
        0 => { // Policy precedence with superseding amendment
            const base_cap: u64 = 150 + (st % 200);
            const amend_cap: u64 = base_cap + 75;
            fact1 = try std.fmt.allocPrint(allocator, "\n[SECTION 2 - POLICY {s}] Initial throughput quota is {d} GB/day unless amended.\n", .{ tag, base_cap });
            fact2 = try std.fmt.allocPrint(allocator, "\n[SECTION 7 - AMENDMENT {s}] Effective immediately, Policy {s} throughput quota is revised to {d} GB/day (supersedes Section 2).\n", .{ tag, tag, amend_cap });
            question = try std.fmt.allocPrint(allocator, "\nBased ONLY on the dossier above, what is the current effective throughput quota in GB/day for Policy {s}? End with exactly one line: ANSWER: <integer>\n", .{tag});
            expected = try std.fmt.allocPrint(allocator, "{d}", .{amend_cap});
        },
        1 => { // Cross-section 2-hop entity attribution
            fact1 = try std.fmt.allocPrint(allocator, "\n[DISPATCH LOG] Unit {s} was reassigned to Relay Sector {s} during quarterly audit.\n", .{ tag, decoy_code });
            fact2 = try std.fmt.allocPrint(allocator, "\n[SECTOR REGISTRY] Relay Sector {s} uses active cryptographic sign-off token {s}.\n", .{ decoy_code, ans_code });
            question = try std.fmt.allocPrint(allocator, "\nBased ONLY on the dossier above, what active cryptographic sign-off token governs Unit {s}? End with exactly one line: ANSWER: <token>\n", .{tag});
            expected = try allocator.dupe(u8, ans_code);
        },
        2 => { // Distributed exception counting across sections
            const n1: u64 = 12 + (st % 15);
            const n2: u64 = 8 + ((st >> 8) % 14);
            const exc: u64 = 3 + ((st >> 16) % 6);
            fact1 = try std.fmt.allocPrint(allocator, "\n[AUDIT BATCH A - {s}] Recorded {d} primary alerts and {d} secondary alerts.\n", .{ tag, n1, n2 });
            fact2 = try std.fmt.allocPrint(allocator, "\n[AUDIT EXEMPTIONS - {s}] Exactly {d} alerts in Batch A were classified as false positives and excluded.\n", .{ tag, exc });
            question = try std.fmt.allocPrint(allocator, "\nFor {s}, how many net valid alerts remain after subtracting false positives from primary + secondary alerts? End with exactly one line: ANSWER: <integer>\n", .{tag});
            expected = try std.fmt.allocPrint(allocator, "{d}", .{n1 + n2 - exc});
        },
        else => { // Temporal superseding bulletin reconstruction
            fact1 = try std.fmt.allocPrint(allocator, "\n[BULLETIN 2026-03-01] Cluster {s} assigned standby code {s} (provisional).\n", .{ tag, decoy_code });
            fact2 = try std.fmt.allocPrint(allocator, "\n[BULLETIN 2026-09-14] Cluster {s} finalized production code {s} (revokes provisional 2026-03-01 code).\n", .{ tag, ans_code });
            question = try std.fmt.allocPrint(allocator, "\nWhat is the finalized production code for Cluster {s}? End with exactly one line: ANSWER: <code>\n", .{tag});
            expected = try allocator.dupe(u8, ans_code);
        },
    }
    defer allocator.free(fact1);
    defer allocator.free(fact2);
    defer allocator.free(question);
    errdefer allocator.free(expected);

    // Build coherent archive filler paragraphs (non-repetitive numbered technical summaries)
    // placing fact1 & fact2 strictly AFTER sink block (`>= pinned_sink_blocks * B`) and
    // strictly BEFORE the final `swa_window + 2*B` tokens!
    var body: std.ArrayList(u8) = .empty;
    errdefer body.deinit(allocator);

    try body.appendSlice(allocator, header);
    // Ensure we clear pinned sink block `0` (>= 32 tokens before fact1).
    var para_id: usize = 0;
    while (true) {
        const cur_toks = try encoder.encodeNoSpecial(allocator, body.items);
        const cur_len = cur_toks.len;
        allocator.free(cur_toks);
        if (cur_len >= (pinned_sink_blocks + 3) * block_size) break;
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

    // Mid-document coherent filler (~40% of target_tokens)
    const mid_target = (target_tokens * 45) / 100;
    while (true) {
        const cur_toks = try encoder.encodeNoSpecial(allocator, body.items);
        const cur_len = cur_toks.len;
        allocator.free(cur_toks);
        if (cur_len >= mid_target) break;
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

    // Tail filler strictly pushing BOTH fact1 and fact2 outside the final `swa_window + 5*B` tokens
    // (leaving >=1 block margin for chat-template suffix & decode mid-block gap `G_t`)!
    const q_toks = try encoder.encodeNoSpecial(allocator, question);
    const q_len = q_toks.len;
    allocator.free(q_toks);
    const tail_min_total = @max(target_tokens, f2_end + swa_window + 5 * block_size + q_len);

    while (true) {
        const cur_toks = try encoder.encodeNoSpecial(allocator, body.items);
        const cur_len = cur_toks.len;
        allocator.free(cur_toks);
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

    try body.appendSlice(allocator, question);
    const final_toks = try encoder.encodeNoSpecial(allocator, body.items);
    const total_tokens = final_toks.len;
    allocator.free(final_toks);

    // Strictly enforce outside-sink, outside-local-W, AND outside decode gap `G_t` (with >=1 block chat margin)!
    const min_ok = (pinned_sink_blocks + 1) * block_size;
    if (f1_start < min_ok or f2_start < min_ok) return error.SupportingFactInsideSinkBlock;
    const elig_blocks = phase6_needles.eligibleRecallBlockCount((total_tokens - 1) / block_size, block_size, swa_window);
    const max_ok_excl = @min(total_tokens -| swa_window, elig_blocks * block_size) -| block_size;
    if (f1_end >= max_ok_excl or f2_end >= max_ok_excl) {
        return error.SupportingFactInsideLocalWindow;
    }

    const spans = try allocator.alloc(GroundedEvidenceSpan, 2);
    spans[0] = .{ .start_tok = f1_start, .end_tok = f1_end };
    spans[1] = .{ .start_tok = f2_start, .end_tok = f2_end };

    return .{
        .prompt = try body.toOwnedSlice(allocator),
        .expected = expected,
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

    // 1. Math (6 tiered subfamilies: systems, modular arithmetic, combinatorics, exact rational, recurrence, weighted multi-step)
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
                sub_name = "linear_system_2x2";
                const x: i64 = @intCast(5 + (st % 25));
                const y: i64 = @intCast(4 + ((st >> 8) % 23));
                const a: i64 = @intCast(2 + ((st >> 16) % 5));
                const b: i64 = @intCast(2 + ((st >> 24) % 5));
                const c: i64 = a + 1;
                const d: i64 = b + 2;
                const r1 = a * x + b * y;
                const r2 = c * x + d * y;
                const ans = 3 * x + 2 * y;
                prompt = try std.fmt.allocPrint(allocator, "Solve the system {d}x + {d}y = {d} and {d}x + {d}y = {d}. Compute 3x + 2y.\nEnd your response with exactly one line: ANSWER: <integer>", .{ a, b, r1, c, d, r2 });
                expected = try std.fmt.allocPrint(allocator, "{d}", .{ans});
                rat = RationalVal.init(ans, 1).?;
            },
            1 => {
                sub_name = "modular_power";
                const base: u64 = 3 + (st % 7);
                const exp_v: u64 = 5 + ((st >> 8) % 8);
                const m: u64 = 13 + ((st >> 16) % 19);
                var acc: u64 = 1;
                for (0..exp_v) |_| acc = (acc * base) % m;
                prompt = try std.fmt.allocPrint(allocator, "Compute ({d}^{d}) mod {d}.\nEnd your response with exactly one line: ANSWER: <integer>", .{ base, exp_v, m });
                expected = try std.fmt.allocPrint(allocator, "{d}", .{acc});
                rat = RationalVal.init(@intCast(acc), 1).?;
            },
            2 => {
                sub_name = "combinatorics_exclusion";
                const n: u64 = 7 + (st % 6); // 7..12
                const total_pairs = (n * (n - 1)) / 2;
                const bad_pairs: u64 = 2 + ((st >> 8) % 4);
                const ans = total_pairs - bad_pairs;
                prompt = try std.fmt.allocPrint(allocator, "From {d} distinct servers, how many unordered pairs can be chosen if exactly {d} specific pairs are incompatible?\nEnd your response with exactly one line: ANSWER: <integer>", .{ n, bad_pairs });
                expected = try std.fmt.allocPrint(allocator, "{d}", .{ans});
                rat = RationalVal.init(@intCast(ans), 1).?;
            },
            3 => {
                sub_name = "exact_rational_prob";
                const red: u64 = 3 + (st % 6);
                const blue: u64 = 4 + ((st >> 8) % 6);
                const tot = red + blue;
                const num = red * (red - 1);
                const den = tot * (tot - 1);
                rat = RationalVal.init(@intCast(num), @intCast(den)).?;
                allow_frac = true;
                prompt = try std.fmt.allocPrint(allocator, "An urn contains {d} red and {d} blue tokens. Two tokens are drawn without replacement. What is the exact probability both are red, as a reduced fraction p/q?\nEnd your response with exactly one line: ANSWER: <p/q>", .{ red, blue });
                expected = try std.fmt.allocPrint(allocator, "{d}/{d}", .{ rat.num, rat.den });
            },
            4 => {
                sub_name = "linear_recurrence";
                const a0: i64 = @intCast(2 + (st % 5));
                const a1: i64 = @intCast(3 + ((st >> 8) % 6));
                var p2 = a0;
                var p1 = a1;
                var cur: i64 = 0;
                for (2..7) |_| {
                    cur = 2 * p1 - p2 + 3;
                    p2 = p1;
                    p1 = cur;
                }
                prompt = try std.fmt.allocPrint(allocator, "A sequence satisfies a_0 = {d}, a_1 = {d}, and a_n = 2*a_{{n-1}} - a_{{n-2}} + 3 for n >= 2. Find a_6.\nEnd your response with exactly one line: ANSWER: <integer>", .{ a0, a1 });
                expected = try std.fmt.allocPrint(allocator, "{d}", .{cur});
                rat = RationalVal.init(cur, 1).?;
            },
            else => {
                sub_name = "weighted_cost";
                const qty1: u64 = 12 + (st % 20);
                const p1: u64 = 17 + ((st >> 8) % 15);
                const qty2: u64 = 9 + ((st >> 16) % 18);
                const p2: u64 = 23 + ((st >> 24) % 14);
                const disc: u64 = 25 + ((st >> 32) % 40);
                const ans = qty1 * p1 + qty2 * p2 - disc;
                prompt = try std.fmt.allocPrint(allocator, "A shipment includes {d} units at {d} credits each and {d} units at {d} credits each, minus a {d}-credit rebate. What is the total cost in credits?\nEnd your response with exactly one line: ANSWER: <integer>", .{ qty1, p1, qty2, p2, disc });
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

    // 3. Instruction Following (6 deterministic structural subfamilies)
    for (0..cfg.tasks_per_category) |i| {
        const sub = i % 6;
        const st = splitMix64(cfg.seed ^ (@as(u64, @intFromEnum(cfg.partition)) *% 0x33333) ^ (i *% 167 + 13));
        var tag_buf: [14]u8 = undefined;
        const tag = phase6_needles.generateOpaqueNonce(&tag_buf, cfg.seed ^ 0x4946, cfg.partition, 0, i, 1);

        var prompt: []u8 = undefined;
        var expected: []u8 = undefined;
        var sub_name: []const u8 = undefined;

        switch (sub) {
            0 => {
                sub_name = "exact_json_object";
                const n = 10 + (st % 80);
                prompt = try std.fmt.allocPrint(allocator, "Output ONLY valid minified JSON with exact keys `id` and `count` where `id` is \"{s}\" and `count` is {d}. End with: ANSWER: <json>", .{ tag, n });
                expected = try std.fmt.allocPrint(allocator, "{{\"id\":\"{s}\",\"count\":{d}}}", .{ tag, n });
            },
            1 => {
                sub_name = "csv_row_exact";
                const v = 100 + (st % 800);
                prompt = try std.fmt.allocPrint(allocator, "Format a single CSV row `code,value,status` with code={s}, value={d}, status=OK (no spaces). End with: ANSWER: <row>", .{ tag, v });
                expected = try std.fmt.allocPrint(allocator, "{s},{d},OK", .{ tag, v });
            },
            2 => {
                sub_name = "sorted_keys_list";
                prompt = try std.fmt.allocPrint(allocator, "Sort these identifiers alphabetically and join with a single hyphen: delta, alpha, gamma, beta.\nEnd with: ANSWER: <joined>", .{});
                expected = try allocator.dupe(u8, "alpha-beta-delta-gamma");
            },
            3 => {
                sub_name = "uppercase_transform";
                prompt = try std.fmt.allocPrint(allocator, "Convert `refract_p6_{d}` to ALL UPPERCASE with hyphens replacing underscores.\nEnd with: ANSWER: <text>", .{10 + (st % 89)});
                expected = try std.fmt.allocPrint(allocator, "REFRACT-P6-{d}", .{10 + (st % 89)});
            },
            4 => {
                sub_name = "reverse_tokens";
                const n1 = 10 + (st % 40);
                const n2 = 50 + ((st >> 8) % 40);
                prompt = try std.fmt.allocPrint(allocator, "Reverse the order of `{d}:{d}:{s}` separated by colons.\nEnd with: ANSWER: <text>", .{ n1, n2, tag });
                expected = try std.fmt.allocPrint(allocator, "{s}:{d}:{d}", .{ tag, n2, n1 });
            },
            else => {
                sub_name = "bracket_envelope";
                prompt = try std.fmt.allocPrint(allocator, "Wrap `{s}` in double square brackets with no inner spaces.\nEnd with: ANSWER: <text>", .{tag});
                expected = try std.fmt.allocPrint(allocator, "[[{s}]]", .{tag});
            },
        }

        suite_hasher.update(prompt);
        suite_hasher.update(expected);
        tasks[idx] = .{
            .task_id = idx,
            .category = .instruction_following,
            .subfamily = sub_name,
            .prompt = prompt,
            .expected_answer = expected,
            .max_new_tokens = budgets[CapabilityCategory.instruction_following.idx()],
        };
        idx += 1;
        t_init += 1;
    }

    // 4. Upgraded Long-Context Grounded QA (2K-8K tokens, ALL supporting facts strictly outside W=512!)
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
            0 => "long_policy_precedence",
            1 => "long_2hop_attribution",
            2 => "long_exception_count",
            else => "long_temporal_supersede",
        };
        suite_hasher.update(built.prompt);
        suite_hasher.update(built.expected);
        tasks[idx] = .{
            .task_id = idx,
            .category = .long_grounded_qa,
            .subfamily = sub_name,
            .prompt = built.prompt,
            .expected_answer = built.expected,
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
