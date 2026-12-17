const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const serve = @import("../serve/mod.zig");
const phase2_eval = @import("phase2_eval.zig");
const phase3_eval = @import("phase3_eval.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase5_lock = @import("phase5_lock.zig");
const phase5_stats = @import("phase5_stats.zig");
const phase5_retrieval = @import("phase5_retrieval.zig");

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;

pub const DEFAULT_PHASE5_LEDGER_PATH: []const u8 = "docs/experiments/wsp/phase5_ledger.jsonl";
pub const DEFAULT_CAPABILITY_SEED: u64 = 2026_1216_0700;
pub const TASKS_PER_CATEGORY: usize = 60;
pub const TOTAL_CAPABILITY_TASKS: usize = TASKS_PER_CATEGORY * CapabilityCategory.ALL.len; // 240
pub const MIN_CONFIRMATION_CAPABILITY_TASKS: usize = 200;

pub const CapabilityError = error{
    Phase4LedgerProtected,
    DrafterMustBeDisabled,
    ConfirmationRequiresPromotionLock,
    ConfirmationSubsetForbidden,
    OracleModeForbiddenOnConfirmation,
    ZeroTasks,
    OutcomeCountMismatch,
    TaskPromptMismatch,
    LowerEncoderDispatchedInRecGen,
    NoModelConfigured,
    NonFiniteLogits,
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

fn utcNowIso8601(buf: *[32]u8) []const u8 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
    const secs: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const epoch = std.time.epoch.EpochSeconds{ .secs = secs };
    const day = epoch.getEpochDay();
    const yd = day.calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = epoch.getDaySeconds();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year,
        md.month.numeric(),
        md.day_index + 1,
        ds.getHoursIntoDay(),
        ds.getMinutesIntoHour(),
        ds.getSecondsIntoMinute(),
    }) catch "1970-01-01T00:00:00Z";
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

fn trimAsciiWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
}

pub fn validatePhase5LedgerPath(path: []const u8) CapabilityError!void {
    if (std.mem.endsWith(u8, path, "phase4_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase3_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase2_ledger.jsonl"))
    {
        return error.Phase4LedgerProtected;
    }
}

// ============================================================================
// 1. Categories & Deterministic Verifier Specifications
// ============================================================================

pub const CapabilityCategory = enum(u8) {
    math = 0,
    instruction_following = 1,
    code_reasoning = 2,
    grounded_qa = 3,

    pub const ALL = [_]CapabilityCategory{
        .math,
        .instruction_following,
        .code_reasoning,
        .grounded_qa,
    };

    pub fn idx(self: CapabilityCategory) usize {
        return @backingInt(self);
    }

    pub fn name(self: CapabilityCategory) []const u8 {
        return @tagName(self);
    }

    pub fn parse(s: []const u8) ?CapabilityCategory {
        inline for (ALL) |c| {
            if (std.mem.eql(u8, s, @tagName(c))) return c;
        }
        return null;
    }
};

pub const JsonValueType = enum {
    string,
    integer,
    boolean,
};

pub const JsonFieldConstraint = struct {
    key: []u8,
    val_type: JsonValueType,
    expected_str: ?[]u8 = null,
    expected_int: ?i64 = null,
    expected_bool: ?bool = null,

    pub fn deinit(self: *JsonFieldConstraint, allocator: std.mem.Allocator) void {
        allocator.free(self.key);
        if (self.expected_str) |s| allocator.free(s);
    }
};

pub const KvPair = struct {
    key: []u8,
    val: []u8,
};

pub const InstructionConstraint = union(enum) {
    json_exact: struct {
        fields: []JsonFieldConstraint,
    },
    csv_exact: struct {
        expected_header: []u8,
        expected_rows: usize, // includes header row
        expected_cols: usize,
        required_row_idx: usize,
        required_col_idx: usize,
        required_cell: []u8,
    },
    numbered_list: struct {
        exact_items: usize,
        forbidden_word: []u8,
    },
    delimited_case: struct {
        prefix: []u8,
        suffix: []u8,
        require_uppercase: bool,
        required_word: []u8,
    },
    word_sentence_count: struct {
        exact_words: usize,
        exact_sentences: usize,
        required_word: []u8,
        forbidden_word: []u8,
    },
    kv_prefixed: struct {
        prefix_line: []u8,
        suffix_line: []u8,
        pairs: []KvPair,
    },

    pub fn deinit(self: *InstructionConstraint, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .json_exact => |*j| {
                for (j.fields) |*f| f.deinit(allocator);
                allocator.free(j.fields);
            },
            .csv_exact => |*c| {
                allocator.free(c.expected_header);
                allocator.free(c.required_cell);
            },
            .numbered_list => |*n| {
                allocator.free(n.forbidden_word);
            },
            .delimited_case => |*d| {
                allocator.free(d.prefix);
                allocator.free(d.suffix);
                allocator.free(d.required_word);
            },
            .word_sentence_count => |*w| {
                allocator.free(w.required_word);
                allocator.free(w.forbidden_word);
            },
            .kv_prefixed => |*k| {
                allocator.free(k.prefix_line);
                allocator.free(k.suffix_line);
                for (k.pairs) |p| {
                    allocator.free(p.key);
                    allocator.free(p.val);
                }
                allocator.free(k.pairs);
            },
        }
    }
};

pub const VerifierSpec = union(enum) {
    math_numeric: struct {
        /// Exact rational value `num / den` (`den > 0`).
        num: i64,
        den: i64,
        tolerance: f64 = 1e-6,
    },
    instruction: InstructionConstraint,
    code_exact: struct {
        expected: []u8,
    },
    grounded_exact: struct {
        expected: []u8,
    },

    pub fn deinit(self: *VerifierSpec, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .math_numeric => {},
            .instruction => |*ic| ic.deinit(allocator),
            .code_exact => |c| allocator.free(c.expected),
            .grounded_exact => |g| allocator.free(g.expected),
        }
    }
};

pub const CapabilityTask = struct {
    task_id: []u8,
    group_id: []u8,
    category: CapabilityCategory,
    subfamily: []const u8,
    user_prompt: []u8,
    prompt_sha256: [64]u8,
    max_new_tokens: usize,
    verifier: VerifierSpec,

    pub fn deinit(self: *CapabilityTask, allocator: std.mem.Allocator) void {
        allocator.free(self.task_id);
        allocator.free(self.group_id);
        allocator.free(self.user_prompt);
        self.verifier.deinit(allocator);
    }
};

pub const CapabilityTaskSuite = struct {
    allocator: std.mem.Allocator,
    seed: u64,
    tasks: []CapabilityTask,
    combined_prompt_sha256: [64]u8,

    pub fn deinit(self: *CapabilityTaskSuite) void {
        for (self.tasks) |*t| t.deinit(self.allocator);
        self.allocator.free(self.tasks);
        self.tasks = &.{};
    }
};

// ============================================================================
// 2. Strict Deterministic CPU Verifiers (Zero LLM Judge, Zero Code Execution)
// ============================================================================

fn stripSpecialStops(raw: []const u8) []const u8 {
    var s = trimAsciiWs(raw);
    const stops = [_][]const u8{ "<|im_end|>", "<|endoftext|>", "</s>" };
    while (true) {
        var changed = false;
        for (stops) |st| {
            if (std.mem.endsWith(u8, s, st)) {
                s = trimAsciiWs(s[0 .. s.len - st.len]);
                changed = true;
            }
        }
        if (!changed) break;
    }
    return s;
}

fn findLastCaseInsensitive(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0 or haystack.len < needle.len) return null;
    var i: usize = haystack.len - needle.len + 1;
    while (i > 0) {
        i -= 1;
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return i;
    }
    return null;
}

fn containsCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or haystack.len < needle.len) return false;
    for (0..haystack.len - needle.len + 1) |i| {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn containsWholeWordCaseInsensitive(haystack: []const u8, word: []const u8) bool {
    if (word.len == 0 or haystack.len < word.len) return false;
    for (0..haystack.len - word.len + 1) |i| {
        if (!std.ascii.eqlIgnoreCase(haystack[i .. i + word.len], word)) continue;
        const left_ok = (i == 0) or !std.ascii.isAlphanumeric(haystack[i - 1]);
        const right_pos = i + word.len;
        const right_ok = (right_pos == haystack.len) or !std.ascii.isAlphanumeric(haystack[right_pos]);
        if (left_ok and right_ok) return true;
    }
    return false;
}

const ParsedNumber = union(enum) {
    rational: struct { num: i64, den: i64 },
    float_val: f64,
};

fn parseStrictSingleNumber(raw: []const u8) ?ParsedNumber {
    var s = trimAsciiWs(raw);
    if (s.len == 0) return null;
    // Allow optional leading `$` or trailing `.` / `%` only when cleanly attached
    if (s[0] == '$') s = trimAsciiWs(s[1..]);
    if (s.len > 0 and s[s.len - 1] == '.') s = s[0 .. s.len - 1];
    if (s.len > 0 and s[s.len - 1] == '%') s = s[0 .. s.len - 1];
    s = trimAsciiWs(s);
    if (s.len == 0 or s.len > 48) return null;

    // Reject any embedded whitespace or extra words (e.g. "42 or 99")
    for (s) |c| {
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') return null;
    }

    // Rational `p/q`
    if (std.mem.indexOfScalar(u8, s, '/')) |slash| {
        if (std.mem.indexOfScalarPos(u8, s, slash + 1, '/') != null) return null;
        const p_str = s[0..slash];
        const q_str = s[slash + 1 ..];
        if (p_str.len == 0 or q_str.len == 0) return null;
        const p = std.fmt.parseInt(i64, p_str, 10) catch return null;
        const q = std.fmt.parseInt(i64, q_str, 10) catch return null;
        if (q == 0) return null;
        const sign: i64 = if ((p < 0) != (q < 0)) -1 else 1;
        const ap: u64 = @abs(p);
        const aq: u64 = @abs(q);
        const g = gcdU64(ap, aq);
        const rn: i64 = sign * @as(i64, @intCast(ap / g));
        const rd: i64 = @intCast(aq / g);
        return .{ .rational = .{ .num = rn, .den = rd } };
    }

    // Strip thousands commas from integer portion only
    var clean_buf: [64]u8 = undefined;
    var n_clean: usize = 0;
    var dot_seen = false;
    for (s, 0..) |c, idx| {
        if (c == ',') {
            if (dot_seen or idx == 0 or idx + 1 >= s.len) return null;
            continue;
        }
        if (c == '.') {
            if (dot_seen) return null;
            dot_seen = true;
        } else if (c == '-' or c == '+') {
            if (idx != 0) return null;
        } else if (!std.ascii.isDigit(c)) {
            return null;
        }
        if (n_clean >= clean_buf.len) return null;
        clean_buf[n_clean] = c;
        n_clean += 1;
    }
    const clean = clean_buf[0..n_clean];
    if (clean.len == 0) return null;

    if (!dot_seen) {
        const v = std.fmt.parseInt(i64, clean, 10) catch return null;
        return .{ .rational = .{ .num = v, .den = 1 } };
    }
    const fv = std.fmt.parseFloat(f64, clean) catch return null;
    if (!std.math.isFinite(fv)) return null;
    return .{ .float_val = fv };
}

/// Extracts the final numeric answer from a math model response:
/// - Prefers the LAST `ANSWER:` marker (extracts up to end-of-line and rejects extra junk/numbers).
/// - Otherwise inspects ONLY the final non-empty line, requiring a single standalone numeric value.
pub fn extractMathAnswer(raw_response: []const u8) ?ParsedNumber {
    const cleaned = stripSpecialStops(raw_response);
    if (cleaned.len == 0) return null;

    if (findLastCaseInsensitive(cleaned, "ANSWER:")) |pos| {
        const after = cleaned[pos + "ANSWER:".len ..];
        const line_end = std.mem.indexOfScalar(u8, after, '\n') orelse after.len;
        return parseStrictSingleNumber(after[0..line_end]);
    }

    // Fallback: last non-empty line must be a single standalone number
    var last_line: []const u8 = "";
    var it = std.mem.splitScalar(u8, cleaned, '\n');
    while (it.next()) |ln| {
        const tr = trimAsciiWs(ln);
        if (tr.len > 0) last_line = tr;
    }
    return parseStrictSingleNumber(last_line);
}

pub fn verifyMathNumeric(raw_response: []const u8, exp_num: i64, exp_den: i64, tolerance: f64) bool {
    if (exp_den <= 0) return false;
    const parsed = extractMathAnswer(raw_response) orelse return false;
    switch (parsed) {
        .rational => |r| {
            const lhs: i128 = @as(i128, r.num) * @as(i128, exp_den);
            const rhs: i128 = @as(i128, exp_num) * @as(i128, r.den);
            return lhs == rhs;
        },
        .float_val => |fv| {
            const ev = @as(f64, @floatFromInt(exp_num)) / @as(f64, @floatFromInt(exp_den));
            return @abs(fv - ev) <= tolerance;
        },
    }
}

fn verifyInstruction(allocator: std.mem.Allocator, raw_response: []const u8, ic: InstructionConstraint) !bool {
    const cleaned = stripSpecialStops(raw_response);
    if (cleaned.len == 0) return false;

    switch (ic) {
        .json_exact => |j| {
            // Reject markdown fences or surrounding prose
            if (cleaned[0] != '{' or cleaned[cleaned.len - 1] != '}') return false;
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, cleaned, .{
                .duplicate_field_behavior = .@"error",
            }) catch return false;
            defer parsed.deinit();
            if (parsed.value != .object) return false;
            const obj = parsed.value.object;
            if (obj.count() != j.fields.len) return false;
            for (j.fields) |f| {
                const v = obj.get(f.key) orelse return false;
                switch (f.val_type) {
                    .string => {
                        if (v != .string) return false;
                        if (f.expected_str) |es| {
                            if (!std.mem.eql(u8, v.string, es)) return false;
                        }
                    },
                    .integer => {
                        if (v != .integer) return false;
                        if (f.expected_int) |ei| {
                            if (v.integer != ei) return false;
                        }
                    },
                    .boolean => {
                        if (v != .bool) return false;
                        if (f.expected_bool) |eb| {
                            if (v.bool != eb) return false;
                        }
                    },
                }
            }
            return true;
        },
        .csv_exact => |c| {
            if (std.mem.indexOf(u8, cleaned, "```") != null) return false;
            var lines: std.ArrayList([]const u8) = .empty;
            defer lines.deinit(allocator);
            var it = std.mem.splitScalar(u8, cleaned, '\n');
            while (it.next()) |ln| {
                const tr = std.mem.trimEnd(u8, ln, "\r");
                if (tr.len == 0) continue;
                try lines.append(allocator, tr);
            }
            if (lines.items.len != c.expected_rows) return false;
            if (!std.mem.eql(u8, trimAsciiWs(lines.items[0]), c.expected_header)) return false;
            for (lines.items, 0..) |row, ri| {
                var cols: usize = 0;
                var cit = std.mem.splitScalar(u8, row, ',');
                while (cit.next()) |cell| {
                    const tc = trimAsciiWs(cell);
                    if (tc.len == 0) return false;
                    if (ri == c.required_row_idx and cols == c.required_col_idx) {
                        if (!std.mem.eql(u8, tc, c.required_cell)) return false;
                    }
                    cols += 1;
                }
                if (cols != c.expected_cols) return false;
            }
            return true;
        },
        .numbered_list => |n| {
            if (containsCaseInsensitive(cleaned, n.forbidden_word)) return false;
            var lines: std.ArrayList([]const u8) = .empty;
            defer lines.deinit(allocator);
            var it = std.mem.splitScalar(u8, cleaned, '\n');
            while (it.next()) |ln| {
                const tr = trimAsciiWs(ln);
                if (tr.len == 0) continue;
                try lines.append(allocator, tr);
            }
            if (lines.items.len != n.exact_items) return false;
            for (lines.items, 0..) |ln, idx| {
                var pfx_buf: [16]u8 = undefined;
                const pfx = std.fmt.bufPrint(&pfx_buf, "{d}. ", .{idx + 1}) catch return false;
                if (!std.mem.startsWith(u8, ln, pfx)) return false;
                const body = trimAsciiWs(ln[pfx.len..]);
                if (body.len == 0) return false;
            }
            return true;
        },
        .delimited_case => |d| {
            if (!std.mem.startsWith(u8, cleaned, d.prefix) or !std.mem.endsWith(u8, cleaned, d.suffix)) return false;
            if (cleaned.len <= d.prefix.len + d.suffix.len) return false;
            const inner = cleaned[d.prefix.len .. cleaned.len - d.suffix.len];
            if (trimAsciiWs(inner).len == 0) return false;
            var alpha_count: usize = 0;
            for (inner) |ch| {
                if (std.ascii.isAlphabetic(ch)) {
                    alpha_count += 1;
                    if (d.require_uppercase and std.ascii.isLower(ch)) return false;
                    if (!d.require_uppercase and std.ascii.isUpper(ch)) return false;
                }
            }
            if (alpha_count == 0) return false;
            if (!containsWholeWordCaseInsensitive(inner, d.required_word)) return false;
            return true;
        },
        .word_sentence_count => |w| {
            if (containsCaseInsensitive(cleaned, w.forbidden_word)) return false;
            if (!containsWholeWordCaseInsensitive(cleaned, w.required_word)) return false;
            var words: usize = 0;
            var sentences: usize = 0;
            var wit = std.mem.tokenizeAny(u8, cleaned, " \t\r\n");
            while (wit.next()) |tok| {
                words += 1;
                const last = tok[tok.len - 1];
                if (last == '.' or last == '!' or last == '?') {
                    sentences += 1;
                }
            }
            return words == w.exact_words and sentences == w.exact_sentences;
        },
        .kv_prefixed => |k| {
            var lines: std.ArrayList([]const u8) = .empty;
            defer lines.deinit(allocator);
            var it = std.mem.splitScalar(u8, cleaned, '\n');
            while (it.next()) |ln| {
                const tr = trimAsciiWs(ln);
                if (tr.len == 0) continue;
                try lines.append(allocator, tr);
            }
            if (lines.items.len != k.pairs.len + 2) return false;
            if (!std.mem.eql(u8, lines.items[0], k.prefix_line)) return false;
            if (!std.mem.eql(u8, lines.items[lines.items.len - 1], k.suffix_line)) return false;
            for (k.pairs, 0..) |p, pi| {
                const ln = lines.items[pi + 1];
                const eq = std.mem.indexOfScalar(u8, ln, '=') orelse return false;
                const lk = trimAsciiWs(ln[0..eq]);
                const lv = trimAsciiWs(ln[eq + 1 ..]);
                if (!std.mem.eql(u8, lk, p.key) or !std.mem.eql(u8, lv, p.val)) return false;
            }
            return true;
        },
    }
}

fn extractOptionalAnswerLine(raw: []const u8) []const u8 {
    const cleaned = stripSpecialStops(raw);
    if (findLastCaseInsensitive(cleaned, "ANSWER:")) |pos| {
        const after = cleaned[pos + "ANSWER:".len ..];
        const nl = std.mem.indexOfScalar(u8, after, '\n') orelse after.len;
        return trimAsciiWs(after[0..nl]);
    }
    return cleaned;
}

/// Normalizer for code reasoning answers: preserves `(`, `)`, `^`, `_`, `-`, `.`, `,`, `:`
/// while lowercasing ASCII letters and collapsing whitespace so `O(n^2)` != `O(n2)` and
/// `O(n)` != `O(n log n)` with zero substring false positives.
pub fn normalizeCodeAnswer(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const extracted = extractOptionalAnswerLine(raw);
    // Strip optional wrapping backticks or single/double quotes
    var s = extracted;
    if (s.len >= 2 and ((s[0] == '`' and s[s.len - 1] == '`') or (s[0] == '"' and s[s.len - 1] == '"'))) {
        s = trimAsciiWs(s[1 .. s.len - 1]);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pending_space = false;
    for (s) |ch| {
        if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') {
            if (out.items.len > 0) pending_space = true;
            continue;
        }
        if (pending_space and out.items.len > 0) try out.append(allocator, ' ');
        pending_space = false;
        try out.append(allocator, std.ascii.toLower(ch));
    }
    return out.toOwnedSlice(allocator);
}

pub fn verifyTaskResponse(
    allocator: std.mem.Allocator,
    task: *const CapabilityTask,
    raw_response: []const u8,
) !bool {
    switch (task.verifier) {
        .math_numeric => |m| return verifyMathNumeric(raw_response, m.num, m.den, m.tolerance),
        .instruction => |ic| return verifyInstruction(allocator, raw_response, ic),
        .code_exact => |c| {
            const np = try normalizeCodeAnswer(allocator, raw_response);
            defer allocator.free(np);
            const ne = try normalizeCodeAnswer(allocator, c.expected);
            defer allocator.free(ne);
            if (ne.len == 0) return false;
            return std.mem.eql(u8, np, ne);
        },
        .grounded_exact => |g| {
            const extracted = extractOptionalAnswerLine(raw_response);
            return phase5_retrieval.scoreExactNormalizedAnswer(allocator, extracted, g.expected);
        },
    }
}

// ============================================================================
// 3. Deterministic 240-Task Suite Generator (60 per Category, Zero P4 Overlap)
// ============================================================================

const MATH_ITEMS_A = [_][]const u8{
    "solar panels",  "copper coils", "ceramic tiles", "brass valves", "optic cables",
    "quartz clocks", "carbon rods",  "linen bolts",   "steel rivets", "timber planks",
};
const MATH_ITEMS_B = [_][]const u8{
    "relay switches", "nickel gears", "glass lenses", "cobalt sensors", "filter cartridges",
    "alloy brackets", "mica sheets",  "slate blocks", "zinc washers",   "bronze bushings",
};
const MATH_NAMES = [_][]const u8{
    "Klara", "Tomas", "Nadia", "Henrik", "Sora", "Dario", "Maren", "Caleb", "Freya", "Rohan",
};

fn buildMathTasks(
    allocator: std.mem.Allocator,
    seed: u64,
    out: *std.ArrayList(CapabilityTask),
) !void {
    var rng = splitMix64(seed ^ 0x4D41_5448_0001);

    // Subfamily 1 (10 tasks): Multi-step inventory & net profit accounting (exact integer)
    for (0..10) |i| {
        rng = splitMix64(rng +% i +% 1);
        const qty_a: i64 = @intCast(11 + (rng % 19));
        rng = splitMix64(rng);
        const price_a: i64 = @intCast(13 + (rng % 23));
        rng = splitMix64(rng);
        const qty_b: i64 = @intCast(7 + (rng % 15));
        rng = splitMix64(rng);
        const price_b: i64 = @intCast(17 + (rng % 19));
        rng = splitMix64(rng);
        const fee: i64 = @intCast(25 + (rng % 70));
        rng = splitMix64(rng);
        const budget: i64 = qty_a * price_a + qty_b * price_b + fee + @as(i64, @intCast(40 + (rng % 210)));
        const rem = budget - (qty_a * price_a + qty_b * price_b + fee);

        const prompt = try std.fmt.allocPrint(
            allocator,
            "{s} has a procurement budget of {d} credits. They purchase {d} {s} at {d} credits each, {d} {s} at {d} credits each, and pay a flat freight fee of {d} credits. How many credits remain in the budget? End your response with exactly one line: ANSWER: <integer>",
            .{ MATH_NAMES[i], budget, qty_a, MATH_ITEMS_A[i], price_a, qty_b, MATH_ITEMS_B[i], price_b, fee },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_math_{d:0>3}", .{out.items.len}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_math_{d:0>3}", .{out.items.len}),
            .category = .math,
            .subfamily = "accounting_multi_step",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 192,
            .verifier = .{ .math_numeric = .{ .num = rem, .den = 1 } },
        });
    }

    // Subfamily 2 (10 tasks): Exact reduced rational fraction arithmetic (a/b + c/d - e/f)
    const dens_a = [_]i64{ 3, 4, 5, 6, 7, 8, 9, 10, 12, 15 };
    const dens_b = [_]i64{ 4, 5, 6, 8, 3, 5, 4, 6, 9, 10 };
    for (0..10) |i| {
        rng = splitMix64(rng +% i +% 11);
        const da = dens_a[i];
        const db = dens_b[i];
        const na: i64 = @intCast(1 + (rng % @as(u64, @intCast(da - 1))));
        rng = splitMix64(rng);
        const nb: i64 = @intCast(1 + (rng % @as(u64, @intCast(db - 1))));
        rng = splitMix64(rng);
        const mult: i64 = @intCast(2 + (rng % 4));
        // Compute (na/da + nb/db) * mult
        const raw_num = (na * db + nb * da) * mult;
        const raw_den = da * db;
        const g: i64 = @intCast(gcdU64(@abs(raw_num), @abs(raw_den)));
        const r_num = @divExact(raw_num, g);
        const r_den = @divExact(raw_den, g);

        const prompt = try std.fmt.allocPrint(
            allocator,
            "Compute the exact simplified fraction or integer value of ({d}/{d} + {d}/{d}) * {d}. Express reduced fractions as p/q. End your response with exactly one line: ANSWER: <value>",
            .{ na, da, nb, db, mult },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_math_{d:0>3}", .{out.items.len}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_math_{d:0>3}", .{out.items.len}),
            .category = .math,
            .subfamily = "rational_fractions",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 192,
            .verifier = .{ .math_numeric = .{ .num = r_num, .den = r_den } },
        });
    }

    // Subfamily 3 (10 tasks): Modular arithmetic & cyclic schedules
    const moduli = [_]i64{ 11, 13, 17, 19, 23, 29, 31, 37, 41, 43 };
    for (0..10) |i| {
        rng = splitMix64(rng +% i +% 21);
        const m = moduli[i];
        const a: i64 = @intCast(14 + (rng % 45));
        rng = splitMix64(rng);
        const b: i64 = @intCast(12 + (rng % 37));
        rng = splitMix64(rng);
        const c: i64 = @intCast(5 + (rng % 29));
        const ans = @mod(a * b + c, m);

        const prompt = try std.fmt.allocPrint(
            allocator,
            "A telemetry ring buffer has {d} slots numbered 0 to {d}. Starting from slot {d}, a cursor advances {d} times by {d} slots per step (wrapping modulo {d}). Which slot number does it land on? End your response with exactly one line: ANSWER: <integer>",
            .{ m, m - 1, c, a, b, m },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_math_{d:0>3}", .{out.items.len}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_math_{d:0>3}", .{out.items.len}),
            .category = .math,
            .subfamily = "modular_arithmetic",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 192,
            .verifier = .{ .math_numeric = .{ .num = ans, .den = 1 } },
        });
    }

    // Subfamily 4 (10 tasks): 2x2 Linear Systems with guaranteed unique integer solutions
    for (0..10) |i| {
        rng = splitMix64(rng +% i +% 31);
        const x: i64 = @intCast(4 + (rng % 16));
        rng = splitMix64(rng);
        const y: i64 = @intCast(3 + (rng % 15));
        const a1: i64 = @intCast(2 + (i % 4));
        const b1: i64 = @intCast(3 + ((i + 1) % 3));
        const a2: i64 = a1 + 2;
        const b2: i64 = @intCast(1 + (i % 2));
        // det = a1*b2 - a2*b1 != 0 since b1 >= 3 > b2 <= 2 and a2 > a1
        const c1 = a1 * x + b1 * y;
        const c2 = a2 * x + b2 * y;
        const target = 2 * x + 3 * y;

        const prompt = try std.fmt.allocPrint(
            allocator,
            "Solve the system of linear equations: {d}x + {d}y = {d} and {d}x + {d}y = {d}. What is the exact value of 2x + 3y? End your response with exactly one line: ANSWER: <integer>",
            .{ a1, b1, c1, a2, b2, c2 },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_math_{d:0>3}", .{out.items.len}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_math_{d:0>3}", .{out.items.len}),
            .category = .math,
            .subfamily = "linear_systems",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 224,
            .verifier = .{ .math_numeric = .{ .num = target, .den = 1 } },
        });
    }

    // Subfamily 5 (10 tasks): Combinatorics (combinations C(n, k) & constrained selection)
    const comb_ns = [_]i64{ 7, 8, 9, 10, 8, 9, 10, 11, 12, 10 };
    const comb_ks = [_]i64{ 3, 3, 3, 3, 4, 4, 4, 3, 3, 2 };
    for (0..10) |i| {
        const n = comb_ns[i];
        const k = comb_ks[i];
        // Compute C(n, k) exactly
        var num: i64 = 1;
        var den: i64 = 1;
        var j: i64 = 1;
        while (j <= k) : (j += 1) {
            num *= (n - k + j);
            den *= j;
        }
        const total_c = @divExact(num, den);
        // Subtract combinations containing a forbidden pair (when k >= 2): C(n-2, k-2)
        var excl: i64 = 1;
        var ed: i64 = 1;
        var m: i64 = 1;
        while (m <= k - 2) : (m += 1) {
            excl *= (n - 2 - (k - 2) + m);
            ed *= m;
        }
        const excl_c = @divExact(excl, ed);
        const ans = total_c - excl_c;

        const prompt = try std.fmt.allocPrint(
            allocator,
            "A laboratory has {d} distinct engineers and must choose an unordered review panel of {d} engineers. Two specific engineers cannot both serve on the same panel. How many valid panels can be formed? End your response with exactly one line: ANSWER: <integer>",
            .{ n, k },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_math_{d:0>3}", .{out.items.len}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_math_{d:0>3}", .{out.items.len}),
            .category = .math,
            .subfamily = "combinatorics",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 224,
            .verifier = .{ .math_numeric = .{ .num = ans, .den = 1 } },
        });
    }

    // Subfamily 6 (10 tasks): Sequential percentage discount + tax (exact integer or 2-decimal rational)
    const base_prices = [_]i64{ 200, 250, 320, 400, 480, 500, 600, 750, 800, 960 };
    const disc_pcts = [_]i64{ 15, 20, 25, 10, 15, 30, 20, 12, 25, 15 };
    const tax_pcts = [_]i64{ 10, 5, 8, 10, 20, 10, 5, 10, 4, 10 };
    for (0..10) |i| {
        const bp = base_prices[i];
        const dp = disc_pcts[i];
        const tp = tax_pcts[i];
        // final = bp * (100 - dp) * (100 + tp) / 10000
        const raw_n = bp * (100 - dp) * (100 + tp);
        const raw_d: i64 = 10000;
        const g: i64 = @intCast(gcdU64(@abs(raw_n), @abs(raw_d)));
        const rn = @divExact(raw_n, g);
        const rd = @divExact(raw_d, g);

        const prompt = try std.fmt.allocPrint(
            allocator,
            "An instrument is listed at {d} dollars. First a {d}% discount is applied, and then a {d}% sales tax is added to the discounted price. What is the final price in dollars (exact integer or decimal)? End your response with exactly one line: ANSWER: <number>",
            .{ bp, dp, tp },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_math_{d:0>3}", .{out.items.len}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_math_{d:0>3}", .{out.items.len}),
            .category = .math,
            .subfamily = "percentage_compound",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 192,
            .verifier = .{ .math_numeric = .{ .num = rn, .den = rd, .tolerance = 1e-6 } },
        });
    }
}

fn buildInstructionTasks(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(CapabilityTask),
) !void {
    // 1. Exact JSON object with exact keys/types/values (10 tasks)
    const json_specs = [_]struct {
        k1: []const u8,
        v1: []const u8,
        k2: []const u8,
        v2: i64,
        k3: []const u8,
        v3: bool,
    }{
        .{ .k1 = "harbor", .v1 = "Bergen", .k2 = "berths", .v2 = 14, .k3 = "tidal", .v3 = true },
        .{ .k1 = "station", .v1 = "Zurich", .k2 = "tracks", .v2 = 26, .k3 = "electric", .v3 = true },
        .{ .k1 = "mineral", .v1 = "garnet", .k2 = "hardness", .v2 = 7, .k3 = "metallic", .v3 = false },
        .{ .k1 = "vessel", .v1 = "Kestrel", .k2 = "crew", .v2 = 18, .k3 = "active", .v3 = true },
        .{ .k1 = "isotope", .v1 = "argon", .k2 = "protons", .v2 = 18, .k3 = "radioactive", .v3 = false },
        .{ .k1 = "archive", .v1 = "Oslo", .k2 = "vaults", .v2 = 9, .k3 = "sealed", .v3 = true },
        .{ .k1 = "alloy", .v1 = "pewter", .k2 = "grade", .v2 = 4, .k3 = "magnetic", .v3 = false },
        .{ .k1 = "observatory", .v1 = "Atacama", .k2 = "domes", .v2 = 12, .k3 = "operational", .v3 = true },
        .{ .k1 = "timber", .v1 = "larch", .k2 = "density", .v2 = 590, .k3 = "hardwood", .v3 = false },
        .{ .k1 = "beacon", .v1 = "Shetland", .k2 = "range", .v2 = 22, .k3 = "automated", .v3 = true },
    };
    for (json_specs, 0..) |js, i| {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Return ONLY a single valid JSON object with NO markdown fences and NO extra text. It must contain EXACTLY these 3 keys and no others: \"{s}\" set to string \"{s}\", \"{s}\" set to integer {d}, and \"{s}\" set to boolean {s}.",
            .{ js.k1, js.v1, js.k2, js.v2, js.k3, if (js.v3) "true" else "false" },
        );
        const fields = try allocator.alloc(JsonFieldConstraint, 3);
        fields[0] = .{ .key = try allocator.dupe(u8, js.k1), .val_type = .string, .expected_str = try allocator.dupe(u8, js.v1) };
        fields[1] = .{ .key = try allocator.dupe(u8, js.k2), .val_type = .integer, .expected_int = js.v2 };
        fields[2] = .{ .key = try allocator.dupe(u8, js.k3), .val_type = .boolean, .expected_bool = js.v3 };
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_if_{d:0>3}", .{i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_if_{d:0>3}", .{i}),
            .category = .instruction_following,
            .subfamily = "json_exact_schema",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 96,
            .verifier = .{ .instruction = .{ .json_exact = .{ .fields = fields } } },
        });
    }

    // 2. Exact CSV row & column count + cell check (10 tasks)
    const csv_specs = [_]struct { hdr: []const u8, n_data: usize, cols: usize, r1_c0: []const u8, topic: []const u8 }{
        .{ .hdr = "code,city,elevation", .n_data = 3, .cols = 3, .r1_c0 = "A1", .topic = "mountain towns with first row code A1" },
        .{ .hdr = "id,river,basin", .n_data = 4, .cols = 3, .r1_c0 = "R01", .topic = "rivers with first row id R01" },
        .{ .hdr = "tag,metal,symbol,group", .n_data = 3, .cols = 4, .r1_c0 = "M1", .topic = "metals with first row tag M1" },
        .{ .hdr = "slot,crop,season", .n_data = 4, .cols = 3, .r1_c0 = "C1", .topic = "crops with first row slot C1" },
        .{ .hdr = "key,bird,habitat", .n_data = 3, .cols = 3, .r1_c0 = "B1", .topic = "birds with first row key B1" },
        .{ .hdr = "ref,bridge,river,span", .n_data = 3, .cols = 4, .r1_c0 = "BR1", .topic = "bridges with first row ref BR1" },
        .{ .hdr = "idx,tree,climate", .n_data = 5, .cols = 3, .r1_c0 = "T1", .topic = "trees with first row idx T1" },
        .{ .hdr = "num,island,sea", .n_data = 3, .cols = 3, .r1_c0 = "I1", .topic = "islands with first row num I1" },
        .{ .hdr = "sku,spice,origin,form", .n_data = 3, .cols = 4, .r1_c0 = "S1", .topic = "spices with first row sku S1" },
        .{ .hdr = "code,glacier,region", .n_data = 4, .cols = 3, .r1_c0 = "G1", .topic = "glaciers with first row code G1" },
    };
    for (csv_specs, 0..) |cs, i| {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Output ONLY raw CSV text (NO markdown fences, NO commentary) with exact header `{s}` followed by EXACTLY {d} data rows ({d} comma-separated non-empty columns per row) describing {s}.",
            .{ cs.hdr, cs.n_data, cs.cols, cs.topic },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_if_{d:0>3}", .{10 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_if_{d:0>3}", .{10 + i}),
            .category = .instruction_following,
            .subfamily = "csv_exact_shape",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 128,
            .verifier = .{ .instruction = .{ .csv_exact = .{
                .expected_header = try allocator.dupe(u8, cs.hdr),
                .expected_rows = cs.n_data + 1,
                .expected_cols = cs.cols,
                .required_row_idx = 1,
                .required_col_idx = 0,
                .required_cell = try allocator.dupe(u8, cs.r1_c0),
            } } },
        });
    }

    // 3. Exact numbered list length + forbidden word (10 tasks)
    const list_specs = [_]struct { n: usize, topic: []const u8, forbid: []const u8 }{
        .{ .n = 4, .topic = "winter safety tips for hikers", .forbid = "snow" },
        .{ .n = 5, .topic = "kitchen utensils", .forbid = "knife" },
        .{ .n = 4, .topic = "musical instruments", .forbid = "piano" },
        .{ .n = 6, .topic = "types of weather phenomena", .forbid = "rain" },
        .{ .n = 5, .topic = "laboratory safety rules", .forbid = "gloves" },
        .{ .n = 4, .topic = "forms of public transportation", .forbid = "train" },
        .{ .n = 5, .topic = "garden vegetables", .forbid = "carrot" },
        .{ .n = 4, .topic = "carpentry hand tools", .forbid = "hammer" },
        .{ .n = 6, .topic = "ocean wildlife species", .forbid = "whale" },
        .{ .n = 5, .topic = "astronomical objects", .forbid = "planet" },
    };
    for (list_specs, 0..) |ls, i| {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Write a numbered list of EXACTLY {d} {s}. Format each item on its own line starting with `1. `, `2. `, ..., `{d}. `. Include NO title, NO intro, and NO outro. Do NOT use the word \"{s}\" anywhere.",
            .{ ls.n, ls.topic, ls.n, ls.forbid },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_if_{d:0>3}", .{20 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_if_{d:0>3}", .{20 + i}),
            .category = .instruction_following,
            .subfamily = "numbered_list_forbidden",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 128,
            .verifier = .{ .instruction = .{ .numbered_list = .{
                .exact_items = ls.n,
                .forbidden_word = try allocator.dupe(u8, ls.forbid),
            } } },
        });
    }

    // 4. Exact uppercase/lowercase + delimiter wrapping (10 tasks)
    const case_specs = [_]struct { pfx: []const u8, sfx: []const u8, upper: bool, word: []const u8 }{
        .{ .pfx = "[[", .sfx = "]]", .upper = true, .word = "GRANITE" },
        .{ .pfx = "<<<", .sfx = ">>>", .upper = false, .word = "harbor" },
        .{ .pfx = "{{", .sfx = "}}", .upper = true, .word = "COMPASS" },
        .{ .pfx = "::", .sfx = "::", .upper = false, .word = "lantern" },
        .{ .pfx = "<BEGIN>", .sfx = "<END>", .upper = true, .word = "QUARTZ" },
        .{ .pfx = "((", .sfx = "))", .upper = false, .word = "meadow" },
        .{ .pfx = "##", .sfx = "##", .upper = true, .word = "TURBINE" },
        .{ .pfx = "||", .sfx = "||", .upper = false, .word = "cedar" },
        .{ .pfx = "[OUT]", .sfx = "[/OUT]", .upper = true, .word = "BEACON" },
        .{ .pfx = "~~", .sfx = "~~", .upper = false, .word = "estuary" },
    };
    for (case_specs, 0..) |cs, i| {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Write a short 3-to-5 word phrase containing the word \"{s}\", written ENTIRELY in {s} letters, wrapped strictly between `{s}` at the start and `{s}` at the end. Output nothing outside those delimiters.",
            .{ cs.word, if (cs.upper) "UPPERCASE" else "lowercase", cs.pfx, cs.sfx },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_if_{d:0>3}", .{30 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_if_{d:0>3}", .{30 + i}),
            .category = .instruction_following,
            .subfamily = "delimited_case_exact",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 64,
            .verifier = .{ .instruction = .{ .delimited_case = .{
                .prefix = try allocator.dupe(u8, cs.pfx),
                .suffix = try allocator.dupe(u8, cs.sfx),
                .require_uppercase = cs.upper,
                .required_word = try allocator.dupe(u8, cs.word),
            } } },
        });
    }

    // 5. Exact word count + exact sentence count + required & forbidden word (10 tasks)
    const ws_specs = [_]struct { words: usize, sents: usize, req: []const u8, forbid: []const u8 }{
        .{ .words = 8, .sents = 2, .req = "bridge", .forbid = "water" },
        .{ .words = 10, .sents = 2, .req = "clock", .forbid = "hour" },
        .{ .words = 9, .sents = 3, .req = "sail", .forbid = "boat" },
        .{ .words = 7, .sents = 1, .req = "copper", .forbid = "wire" },
        .{ .words = 12, .sents = 2, .req = "forest", .forbid = "green" },
        .{ .words = 6, .sents = 2, .req = "stone", .forbid = "rock" },
        .{ .words = 10, .sents = 2, .req = "harbor", .forbid = "ship" },
        .{ .words = 8, .sents = 2, .req = "violin", .forbid = "music" },
        .{ .words = 9, .sents = 1, .req = "glacier", .forbid = "cold" },
        .{ .words = 11, .sents = 2, .req = "archive", .forbid = "book" },
    };
    for (ws_specs, 0..) |ws, i| {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Write EXACTLY {d} words forming EXACTLY {d} complete sentence(s) (each ending with `.`, `!`, or `?`). You MUST include the exact word \"{s}\" and MUST NOT use the word \"{s}\". Output ONLY the sentence(s).",
            .{ ws.words, ws.sents, ws.req, ws.forbid },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_if_{d:0>3}", .{40 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_if_{d:0>3}", .{40 + i}),
            .category = .instruction_following,
            .subfamily = "word_sentence_exact",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 96,
            .verifier = .{ .instruction = .{ .word_sentence_count = .{
                .exact_words = ws.words,
                .exact_sentences = ws.sents,
                .required_word = try allocator.dupe(u8, ws.req),
                .forbidden_word = try allocator.dupe(u8, ws.forbid),
            } } },
        });
    }

    // 6. Exact prefix/suffix + ordered key=value record (10 tasks)
    const kv_specs = [_]struct { pfx: []const u8, sfx: []const u8, k1: []const u8, v1: []const u8, k2: []const u8, v2: []const u8, k3: []const u8, v3: []const u8 }{
        .{ .pfx = "RECORD_START", .sfx = "RECORD_END", .k1 = "node", .v1 = "nordic-4", .k2 = "port", .v2 = "8443", .k3 = "mode", .v3 = "readonly" },
        .{ .pfx = "HEADER_V1", .sfx = "FOOTER_V1", .k1 = "region", .v1 = "alpine", .k2 = "tier", .v2 = "silver", .k3 = "quota", .v3 = "512" },
        .{ .pfx = "---BEGIN---", .sfx = "---END---", .k1 = "queue", .v1 = "ingest", .k2 = "workers", .v2 = "16", .k3 = "retry", .v3 = "off" },
        .{ .pfx = "MANIFEST_OPEN", .sfx = "MANIFEST_CLOSE", .k1 = "shard", .v1 = "S09", .k2 = "codec", .v2 = "zstd", .k3 = "crc", .v3 = "strict" },
        .{ .pfx = "[CONFIG]", .sfx = "[/CONFIG]", .k1 = "cache", .v1 = "bounded", .k2 = "cap_mb", .v2 = "256", .k3 = "evict", .v3 = "salience" },
        .{ .pfx = "AUDIT_TOP", .sfx = "AUDIT_BOT", .k1 = "gate", .v1 = "G7", .k2 = "seed", .v2 = "9001", .k3 = "drafter", .v3 = "disabled" },
        .{ .pfx = "PACKET_IN", .sfx = "PACKET_OUT", .k1 = "proto", .v1 = "quic", .k2 = "mtu", .v2 = "1280", .k3 = "ecn", .v3 = "yes" },
        .{ .pfx = "LEDGER_ROW", .sfx = "LEDGER_DONE", .k1 = "run", .v1 = "R42", .k2 = "split", .v2 = "confirm", .k3 = "sealed", .v3 = "true" },
        .{ .pfx = "SENSOR_HDR", .sfx = "SENSOR_FTR", .k1 = "unit", .v1 = "kelvin", .k2 = "rate", .v2 = "20hz", .k3 = "drift", .v3 = "zero" },
        .{ .pfx = "BUILD_SPEC", .sfx = "BUILD_END", .k1 = "arch", .v1 = "arm64", .k2 = "opt", .v2 = "fast", .k3 = "abi", .v3 = "v3" },
    };
    for (kv_specs, 0..) |kv, i| {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Output EXACTLY 5 lines with no extra text:\nLine 1: {s}\nLine 2: {s}={s}\nLine 3: {s}={s}\nLine 4: {s}={s}\nLine 5: {s}",
            .{ kv.pfx, kv.k1, kv.v1, kv.k2, kv.v2, kv.k3, kv.v3, kv.sfx },
        );
        const pairs = try allocator.alloc(KvPair, 3);
        pairs[0] = .{ .key = try allocator.dupe(u8, kv.k1), .val = try allocator.dupe(u8, kv.v1) };
        pairs[1] = .{ .key = try allocator.dupe(u8, kv.k2), .val = try allocator.dupe(u8, kv.v2) };
        pairs[2] = .{ .key = try allocator.dupe(u8, kv.k3), .val = try allocator.dupe(u8, kv.v3) };
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_if_{d:0>3}", .{50 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_if_{d:0>3}", .{50 + i}),
            .category = .instruction_following,
            .subfamily = "kv_prefix_suffix",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 96,
            .verifier = .{ .instruction = .{ .kv_prefixed = .{
                .prefix_line = try allocator.dupe(u8, kv.pfx),
                .suffix_line = try allocator.dupe(u8, kv.sfx),
                .pairs = pairs,
            } } },
        });
    }
}

fn buildCodeReasoningTasks(
    allocator: std.mem.Allocator,
    seed: u64,
    out: *std.ArrayList(CapabilityTask),
) !void {
    var rng = splitMix64(seed ^ 0x434F_4445_0003);

    // 1. Zig loop / accumulator / conditional trace (10 tasks)
    for (0..10) |i| {
        rng = splitMix64(rng +% i +% 1);
        var arr: [6]i32 = undefined;
        for (0..6) |j| {
            rng = splitMix64(rng);
            arr[j] = @intCast(2 + (rng % 14));
        }
        const thresh: i32 = @intCast(6 + (i % 5));
        var acc: i32 = 0;
        for (arr, 0..) |v, idx| {
            if (v > thresh) {
                acc += v * @as(i32, @intCast(idx + 1));
            } else {
                acc -= v;
            }
        }
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Trace the following Zig function and give its exact integer return value.\n```zig\npub fn compute() i32 {{\n    const a = [_]i32{{ {d}, {d}, {d}, {d}, {d}, {d} }};\n    var acc: i32 = 0;\n    for (a, 0..) |v, idx| {{\n        if (v > {d}) acc += v * @as(i32, @intCast(idx + 1)) else acc -= v;\n    }}\n    return acc;\n}}\n```\nEnd your response with exactly one line: ANSWER: <integer>",
            .{ arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], thresh },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_code_{d:0>3}", .{i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_code_{d:0>3}", .{i}),
            .category = .code_reasoning,
            .subfamily = "zig_trace",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 192,
            .verifier = .{ .code_exact = .{ .expected = try std.fmt.allocPrint(allocator, "{d}", .{acc}) } },
        });
    }

    // 2. C integer arithmetic & bitwise shift/mask trace (10 tasks)
    for (0..10) |i| {
        rng = splitMix64(rng +% i +% 17);
        const start_x: u32 = @intCast(15 + (rng % 48));
        const mask: u32 = @intCast(7 + (i % 4) * 4);
        const add_k: u32 = @intCast(3 + (i % 5));
        var x = start_x;
        for (0..4) |step| {
            if ((x & 1) == 1) {
                x = (x >> 1) + add_k + @as(u32, @intCast(step));
            } else {
                x = (x ^ mask) + 1;
            }
        }
        const prompt = try std.fmt.allocPrint(
            allocator,
            "What exact integer does this C snippet print?\n```c\nunsigned int x = {d};\nfor (unsigned int s = 0; s < 4; s++) {{\n    if (x & 1) x = (x >> 1) + {d} + s;\n    else x = (x ^ {d}) + 1;\n}}\nprintf(\"%u\\n\", x);\n```\nEnd your response with exactly one line: ANSWER: <integer>",
            .{ start_x, add_k, mask },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_code_{d:0>3}", .{10 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_code_{d:0>3}", .{10 + i}),
            .category = .code_reasoning,
            .subfamily = "c_bitwise_trace",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 192,
            .verifier = .{ .code_exact = .{ .expected = try std.fmt.allocPrint(allocator, "{d}", .{x}) } },
        });
    }

    // 3. Python string & list transform trace (10 tasks)
    const py_words = [_][]const u8{
        "quartz", "cobalt", "falcon",  "harbor", "marble",
        "cedar",  "garnet", "lantern", "meadow", "beacon",
    };
    const py_steps = [_]usize{ 2, 2, 3, 2, 2, 2, 3, 2, 2, 3 };
    for (0..10) |i| {
        const w = py_words[i];
        const st = py_steps[i];
        // Emulate `w[::-1][::st].upper()`
        var rev_slice: std.ArrayList(u8) = .empty;
        defer rev_slice.deinit(allocator);
        var idx: usize = 0;
        var pos: usize = w.len;
        while (pos > 0) {
            pos -= 1;
            if (idx % st == 0) try rev_slice.append(allocator, std.ascii.toUpper(w[pos]));
            idx += 1;
        }
        const prompt = try std.fmt.allocPrint(
            allocator,
            "What exact string does this Python expression evaluate to?\n```python\ns = \"{s}\"\nprint(s[::-1][::{d}].upper())\n```\nEnd your response with exactly one line: ANSWER: <string>",
            .{ w, st },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_code_{d:0>3}", .{20 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_code_{d:0>3}", .{20 + i}),
            .category = .code_reasoning,
            .subfamily = "python_string_trace",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 128,
            .verifier = .{ .code_exact = .{ .expected = try rev_slice.toOwnedSlice(allocator) } },
        });
    }

    // 4. SQL query aggregate prediction (10 tasks)
    for (0..10) |i| {
        rng = splitMix64(rng +% i +% 41);
        const v1: i64 = @intCast(10 + (rng % 30));
        rng = splitMix64(rng);
        const v2: i64 = @intCast(15 + (rng % 35));
        rng = splitMix64(rng);
        const v3: i64 = @intCast(8 + (rng % 25));
        rng = splitMix64(rng);
        const v4: i64 = @intCast(20 + (rng % 30));
        rng = splitMix64(rng);
        const v5: i64 = @intCast(12 + (rng % 28));
        const min_val: i64 = @intCast(18 + (i % 7));

        const rows = [_]struct { dept: []const u8, score: i64 }{
            .{ .dept = "ENG", .score = v1 },
            .{ .dept = "OPS", .score = v2 },
            .{ .dept = "ENG", .score = v3 },
            .{ .dept = "ENG", .score = v4 },
            .{ .dept = "OPS", .score = v5 },
        };
        var sum_eng: i64 = 0;
        for (rows) |r| {
            if (std.mem.eql(u8, r.dept, "ENG") and r.score >= min_val) sum_eng += r.score;
        }
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Given SQL table `metrics(dept, score)` with 5 rows:\n('ENG', {d}), ('OPS', {d}), ('ENG', {d}), ('ENG', {d}), ('OPS', {d})\nWhat single integer does `SELECT COALESCE(SUM(score), 0) FROM metrics WHERE dept = 'ENG' AND score >= {d};` return?\nEnd your response with exactly one line: ANSWER: <integer>",
            .{ v1, v2, v3, v4, v5, min_val },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_code_{d:0>3}", .{30 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_code_{d:0>3}", .{30 + i}),
            .category = .code_reasoning,
            .subfamily = "sql_query_eval",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 128,
            .verifier = .{ .code_exact = .{ .expected = try std.fmt.allocPrint(allocator, "{d}", .{sum_eng}) } },
        });
    }

    // 5. Off-by-one / boundary bug line identification (10 tasks)
    const bug_specs = [_]struct { snippet: []const u8, bug_line: usize }{
        .{
            .snippet = "1: pub fn sumPrefix(a: []const i32) i32 {\n2:     var total: i32 = 0;\n3:     var i: usize = 0;\n4:     while (i <= a.len) : (i += 1) {\n5:         total += a[i];\n6:     }\n7:     return total;\n8: }",
            .bug_line = 4,
        },
        .{
            .snippet = "1: int last_element(const int *arr, int n) {\n2:     if (n <= 0) return -1;\n3:     int idx = n;\n4:     return arr[idx];\n5: }",
            .bug_line = 3,
        },
        .{
            .snippet = "1: def count_positive(nums):\n2:     total = 1\n3:     for x in nums:\n4:         if x > 0:\n5:             total += 1\n6:     return total",
            .bug_line = 2,
        },
        .{
            .snippet = "1: pub fn findMin(a: []const i32) i32 {\n2:     var best: i32 = 0;\n3:     for (a) |x| {\n4:         if (x < best) best = x;\n5:     }\n6:     return best;\n7: }\n// Fails when all elements in `a` are strictly positive",
            .bug_line = 2,
        },
        .{
            .snippet = "1: def is_sorted_asc(arr):\n2:     for i in range(len(arr)):\n3:         if arr[i] > arr[i + 1]:\n4:             return False\n5:     return True",
            .bug_line = 2,
        },
        .{
            .snippet = "1: int product_array(const int *a, int n) {\n2:     int prod = 0;\n3:     for (int i = 0; i < n; i++) {\n4:         prod *= a[i];\n5:     }\n6:     return prod;\n7: }",
            .bug_line = 2,
        },
        .{
            .snippet = "1: pub fn reverseInPlace(buf: []u8) void {\n2:     var l: usize = 0;\n3:     var r: usize = buf.len;\n4:     while (l < r) {\n5:         std.mem.swap(u8, &buf[l], &buf[r]);\n6:         l += 1;\n7:         r -= 1;\n8:     }\n9: }",
            .bug_line = 3,
        },
        .{
            .snippet = "1: def binary_search(a, target):\n2:     lo, hi = 0, len(a) - 1\n3:     while lo < hi:\n4:         mid = (lo + hi) // 2\n5:         if a[mid] == target: return mid\n6:         elif a[mid] < target: lo = mid + 1\n7:         else: hi = mid - 1\n8:     return -1\n# Misses target when lo == hi",
            .bug_line = 3,
        },
        .{
            .snippet = "1: int count_even(const int *a, int n) {\n2:     int c = 0;\n3:     for (int i = 1; i < n; i++) {\n4:         if (a[i] % 2 == 0) c++;\n5:     }\n6:     return c;\n7: }\n// Must inspect all elements 0..n-1",
            .bug_line = 3,
        },
        .{
            .snippet = "1: def strip_last_char(s):\n2:     if len(s) == 0:\n3:         return ''\n4:     return s[:-2]\n# Intended to remove exactly 1 trailing character",
            .bug_line = 4,
        },
    };
    for (bug_specs, 0..) |bs, i| {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "Identify the SINGLE 1-based line number containing the boundary/initialization bug in the following snippet:\n{s}\nReply with `ANSWER: LINE <number>` only.",
            .{bs.snippet},
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_code_{d:0>3}", .{40 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_code_{d:0>3}", .{40 + i}),
            .category = .code_reasoning,
            .subfamily = "bug_line_static",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 96,
            .verifier = .{ .code_exact = .{ .expected = try std.fmt.allocPrint(allocator, "LINE {d}", .{bs.bug_line}) } },
        });
    }

    // 6. Tight asymptotic worst-case time complexity classification (10 tasks)
    const comp_specs = [_]struct { snippet: []const u8, big_o: []const u8 }{
        .{ .snippet = "for i in range(n):\n    for j in range(i, n):\n        s += a[i] * a[j]", .big_o = "O(n^2)" },
        .{ .snippet = "while n > 1:\n    n = n // 2\n    steps += 1", .big_o = "O(log n)" },
        .{ .snippet = "def f(a): return a[0] + a[-1]", .big_o = "O(1)" },
        .{ .snippet = "for x in arr:\n    seen.add(x)  # hash set O(1) expected insert\nreturn len(seen)", .big_o = "O(n)" },
        .{ .snippet = "def rec(a):\n    if len(a) <= 1: return a\n    m = len(a) // 2\n    return merge(rec(a[:m]), rec(a[m:]))  # merge is O(len(a))", .big_o = "O(n log n)" },
        .{ .snippet = "for i in range(n):\n    k = 1\n    while k < n:\n        k *= 2", .big_o = "O(n log n)" },
        .{ .snippet = "for i in range(0, n, 3):\n    total += a[i]", .big_o = "O(n)" },
        .{ .snippet = "for i in range(n):\n    for j in range(100):\n        total += a[i] + j", .big_o = "O(n)" },
        .{ .snippet = "lo, hi = 0, n - 1\nwhile lo <= hi:\n    mid = (lo + hi) // 2\n    if a[mid] < t: lo = mid + 1\n    else: hi = mid - 1", .big_o = "O(log n)" },
        .{ .snippet = "for i in range(n):\n    for j in range(n):\n        if a[i] == b[j]: c += 1", .big_o = "O(n^2)" },
    };
    for (comp_specs, 0..) |cs, i| {
        const prompt = try std.fmt.allocPrint(
            allocator,
            "What is the tight worst-case time complexity of this code as a function of n? Choose strictly one from: O(1), O(log n), O(n), O(n log n), O(n^2).\n```\n{s}\n```\nEnd your response with exactly one line: ANSWER: <Big-O>",
            .{cs.snippet},
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_code_{d:0>3}", .{50 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_code_{d:0>3}", .{50 + i}),
            .category = .code_reasoning,
            .subfamily = "complexity_analysis",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 96,
            .verifier = .{ .code_exact = .{ .expected = try allocator.dupe(u8, cs.big_o) } },
        });
    }
}

const QA_FILLER_PARAGRAPHS = [_][]const u8{
    "Quarterly infrastructure bulletins summarize hydraulic valve inspections, transformer oil conductivity readings, and embankment drainage checks conducted across northern watershed installations prior to winter freeze-up. Maintenance supervisors reconcile spare-parts ledgers with regional depot shipments and verify calibration certificates on pressure transducers before closing seasonal work orders.",
    "Coastal hydrography logs record semi-diurnal tidal amplitudes, salinity stratification gradients, and buoy mooring tensions collected along sheltered fjord approaches. Cartographers cross-verify acoustic sounding lines against historical chart benchmarks while harbor pilots update draft clearance advisories for bulk cargo vessels entering inner basins.",
    "Botanical seed banks archive germination percentages, cold-storage humidity tolerances, and provenance coordinates for alpine conifer and meadow grass accessions. Curators periodically sample vacuum-sealed foil packets to confirm embryo viability and distribute duplicate lots to partner glasshouses in temperate valleys.",
    "Metallurgical testing benches measure tensile yield thresholds, Charpy impact toughness, and grain-boundary carbide distributions across heat-treated bronze and marine stainless forgings. Quality auditors archive spectrometer coupons alongside furnace thermocouple logs so every propeller shaft retains end-to-end melt traceability.",
};

const QA_UNITS = [_][]const u8{
    "Alder-Station", "Birch-Depot",   "Cedar-Relay",    "Dune-Outpost", "Elm-Harbor",
    "Fjord-Tower",   "Granite-Vault", "Heath-Terminal", "Ivy-Bridge",   "Juniper-Lock",
    "Kelp-Pier",     "Larch-Silo",    "Moss-Foundry",   "Nettle-Pier",  "Ochre-Beacon",
};
const QA_CITIES = [_][]const u8{
    "Tromso",    "Gothenburg", "Aarhus", "Tallinn",   "Gdansk",
    "Reykjavik", "Aberdeen",   "Lubeck", "Stavanger", "Turku",
    "Malmo",     "Odense",     "Bremen", "Aalborg",   "Kiel",
};
const QA_LEADS = [_][]const u8{
    "Dr. Ingrid Solberg", "Dr. Kasper Lind",    "Dr. Astrid Nyman", "Dr. Mikkel Vester", "Dr. Signe Holm",
    "Dr. Einar Bakke",    "Dr. Freja Dal",      "Dr. Oskar Berg",   "Dr. Linnea Krogh",  "Dr. Torben Hauge",
    "Dr. Maja Strand",    "Dr. Soren Kjeldsen", "Dr. Hanna Vik",    "Dr. Nils Sorensen", "Dr. Ida Nygaard",
};

fn buildGroundedQaTasks(
    allocator: std.mem.Allocator,
    seed: u64,
    out: *std.ArrayList(CapabilityTask),
) !void {
    var rng = splitMix64(seed ^ 0x4751_4100_0004);

    // 1. Multi-fact numeric aggregation across fresh passage (15 tasks)
    for (0..15) |i| {
        rng = splitMix64(rng +% i +% 1);
        const a1: i64 = @intCast(18 + (rng % 45));
        rng = splitMix64(rng);
        const a2: i64 = @intCast(22 + (rng % 40));
        rng = splitMix64(rng);
        const a3: i64 = @intCast(15 + (rng % 50));
        rng = splitMix64(rng);
        const a4: i64 = @intCast(19 + (rng % 42));
        rng = splitMix64(rng);
        const a5: i64 = @intCast(25 + (rng % 38));
        const target_sector = if ((i & 1) == 0) "NORTH" else "COAST";
        const sum_val = if ((i & 1) == 0) (a1 + a3 + a5) else (a2 + a4);

        const prompt = try std.fmt.allocPrint(
            allocator,
            "Read the operational report carefully.\n\n{s}\n\nFacility Ledger:\n- {s} (sector NORTH): stored {d} metric tons of ballast.\n- {s} (sector COAST): stored {d} metric tons of ballast.\n\n{s}\n\n- {s} (sector NORTH): stored {d} metric tons of ballast.\n- {s} (sector COAST): stored {d} metric tons of ballast.\n\n{s}\n\n- {s} (sector NORTH): stored {d} metric tons of ballast.\n\nQuestion: What is the total metric tons of ballast stored across all facilities in sector {s}? Reply with ONLY `ANSWER: <integer>`.",
            .{
                QA_FILLER_PARAGRAPHS[i % QA_FILLER_PARAGRAPHS.len],
                QA_UNITS[i % QA_UNITS.len],
                a1,
                QA_UNITS[(i + 1) % QA_UNITS.len],
                a2,
                QA_FILLER_PARAGRAPHS[(i + 1) % QA_FILLER_PARAGRAPHS.len],
                QA_UNITS[(i + 2) % QA_UNITS.len],
                a3,
                QA_UNITS[(i + 3) % QA_UNITS.len],
                a4,
                QA_FILLER_PARAGRAPHS[(i + 2) % QA_FILLER_PARAGRAPHS.len],
                QA_UNITS[(i + 4) % QA_UNITS.len],
                a5,
                target_sector,
            },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_qa_{d:0>3}", .{i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_qa_{d:0>3}", .{i}),
            .category = .grounded_qa,
            .subfamily = "multi_fact_aggregation",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 64,
            .verifier = .{ .grounded_exact = .{ .expected = try std.fmt.allocPrint(allocator, "{d}", .{sum_val}) } },
        });
    }

    // 2. Temporal update & contradiction resolution (15 tasks)
    for (0..15) |i| {
        rng = splitMix64(rng +% i +% 23);
        const unit = QA_UNITS[i];
        const other = QA_UNITS[(i + 5) % QA_UNITS.len];
        const stale_code: u32 = @intCast(2100 + (rng % 3000));
        rng = splitMix64(rng);
        const mid_code: u32 = @intCast(5200 + (rng % 2000));
        rng = splitMix64(rng);
        const final_code: u32 = @intCast(7300 + (rng % 2500));
        rng = splitMix64(rng);
        const other_code: u32 = @intCast(1100 + (rng % 900));

        const prompt = try std.fmt.allocPrint(
            allocator,
            "Read the chronological dispatch log carefully.\n\n[Day 1] Initial directive assigns {s} frequency channel {d} and {s} frequency channel {d}.\n\n{s}\n\n[Day 4] Revision A supersedes Day 1: {s} is moved to frequency channel {d}.\n\n{s}\n\n[Day 9] Revision B supersedes all earlier directives for {s}: active frequency channel is now {d}. ({s} remains unchanged.)\n\n{s}\n\nQuestion: After Day 9, what is the final active frequency channel for {s}? Reply with ONLY `ANSWER: <integer>`.",
            .{
                unit,
                stale_code,
                other,
                other_code,
                QA_FILLER_PARAGRAPHS[(i + 1) % QA_FILLER_PARAGRAPHS.len],
                unit,
                mid_code,
                QA_FILLER_PARAGRAPHS[(i + 2) % QA_FILLER_PARAGRAPHS.len],
                unit,
                final_code,
                other,
                QA_FILLER_PARAGRAPHS[(i + 3) % QA_FILLER_PARAGRAPHS.len],
                unit,
            },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_qa_{d:0>3}", .{15 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_qa_{d:0>3}", .{15 + i}),
            .category = .grounded_qa,
            .subfamily = "temporal_resolution",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 48,
            .verifier = .{ .grounded_exact = .{ .expected = try std.fmt.allocPrint(allocator, "{d}", .{final_code}) } },
        });
    }

    // 3. 3-hop relational chain synthesis across separated paragraphs (15 tasks)
    for (0..15) |i| {
        const unit = QA_UNITS[i];
        const dist_unit = QA_UNITS[(i + 3) % QA_UNITS.len];
        const city = QA_CITIES[(i * 2 + 1) % QA_CITIES.len];
        const dist_city = QA_CITIES[(i * 2 + 4) % QA_CITIES.len];
        const lead = QA_LEADS[(i * 3 + 2) % QA_LEADS.len];
        const dist_lead = QA_LEADS[(i * 3 + 7) % QA_LEADS.len];

        const prompt = try std.fmt.allocPrint(
            allocator,
            "Read the directory dossier carefully.\n\nSection A: Project Horizon-{d} is hosted exclusively at {s}. Project Meridian-{d} is hosted at {s}.\n\n{s}\n\nSection B: Facility {s} reports operationally to the regional hub in {s}. Facility {s} reports to the hub in {s}.\n\n{s}\n\nSection C: The regional hub in {s} is directed by {s}. The hub in {s} is directed by {s}.\n\n{s}\n\nQuestion: Who directs the regional hub overseeing the facility that hosts Project Horizon-{d}? Reply with ONLY `ANSWER: <full name with title>`.",
            .{
                100 + i,
                unit,
                200 + i,
                dist_unit,
                QA_FILLER_PARAGRAPHS[i % QA_FILLER_PARAGRAPHS.len],
                unit,
                city,
                dist_unit,
                dist_city,
                QA_FILLER_PARAGRAPHS[(i + 2) % QA_FILLER_PARAGRAPHS.len],
                city,
                lead,
                dist_city,
                dist_lead,
                QA_FILLER_PARAGRAPHS[(i + 3) % QA_FILLER_PARAGRAPHS.len],
                100 + i,
            },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_qa_{d:0>3}", .{30 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_qa_{d:0>3}", .{30 + i}),
            .category = .grounded_qa,
            .subfamily = "multihop_synthesis",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 48,
            .verifier = .{ .grounded_exact = .{ .expected = try allocator.dupe(u8, lead) } },
        });
    }

    // 4. Multi-constraint entity elimination across 5 candidates (15 tasks)
    for (0..15) |i| {
        const c0 = QA_UNITS[(i + 0) % QA_UNITS.len];
        const c1 = QA_UNITS[(i + 1) % QA_UNITS.len];
        const c2 = QA_UNITS[(i + 2) % QA_UNITS.len];
        const c3 = QA_UNITS[(i + 3) % QA_UNITS.len];
        const c4 = QA_UNITS[(i + 4) % QA_UNITS.len];
        const winner_idx = i % 5;
        const cands = [_][]const u8{ c0, c1, c2, c3, c4 };
        const winner = cands[winner_idx];

        // Construct 5 candidate descriptions where ONLY `winner_idx` satisfies ALL 3 constraints:
        // (1) tier == "Tier-A", (2) capacity >= 400, (3) backup == "dual-feed"
        var desc: std.ArrayList(u8) = .empty;
        defer desc.deinit(allocator);
        for (cands, 0..) |nm, ci| {
            const tier: []const u8 = if (ci == winner_idx or ci == (winner_idx + 1) % 5 or ci == (winner_idx + 2) % 5) "Tier-A" else "Tier-B";
            const cap: usize = if (ci == winner_idx or ci == (winner_idx + 2) % 5 or ci == (winner_idx + 3) % 5) 420 + ci * 15 else 280 + ci * 10;
            const bkp: []const u8 = if (ci == winner_idx or ci == (winner_idx + 1) % 5 or ci == (winner_idx + 4) % 5) "dual-feed" else "single-feed";
            try desc.print(allocator, "- {s}: classification={s}, capacity={d} MW, power={s}.\n", .{ nm, tier, cap, bkp });
        }

        const prompt = try std.fmt.allocPrint(
            allocator,
            "Read the site qualification table carefully.\n\n{s}\n\nCandidate Sites:\n{s}\n{s}\n\nQuestion: Which single site satisfies ALL three requirements: classification Tier-A, capacity at least 400 MW, AND dual-feed power? Reply with ONLY `ANSWER: <site name>`.",
            .{
                QA_FILLER_PARAGRAPHS[(i + 1) % QA_FILLER_PARAGRAPHS.len],
                desc.items,
                QA_FILLER_PARAGRAPHS[(i + 3) % QA_FILLER_PARAGRAPHS.len],
            },
        );
        try out.append(allocator, .{
            .task_id = try std.fmt.allocPrint(allocator, "cap_qa_{d:0>3}", .{45 + i}),
            .group_id = try std.fmt.allocPrint(allocator, "grp_qa_{d:0>3}", .{45 + i}),
            .category = .grounded_qa,
            .subfamily = "constraint_elimination",
            .user_prompt = prompt,
            .prompt_sha256 = phase3_eval.hashBytesHex(prompt),
            .max_new_tokens = 48,
            .verifier = .{ .grounded_exact = .{ .expected = try allocator.dupe(u8, winner) } },
        });
    }
}

/// Deterministically generates the complete fresh 240-task capability evaluation suite
/// (60 tasks per category across Math, Instruction Following, Code Reasoning, Grounded QA),
/// strictly disjoint from the Phase IV 42-item screen.
pub fn buildCapabilityTaskSuite(
    allocator: std.mem.Allocator,
    seed: u64,
) !CapabilityTaskSuite {
    var list: std.ArrayList(CapabilityTask) = .empty;
    errdefer {
        for (list.items) |*t| t.deinit(allocator);
        list.deinit(allocator);
    }
    try list.ensureTotalCapacity(allocator, TOTAL_CAPABILITY_TASKS);

    try buildMathTasks(allocator, seed, &list);
    try buildInstructionTasks(allocator, &list);
    try buildCodeReasoningTasks(allocator, seed, &list);
    try buildGroundedQaTasks(allocator, seed, &list);

    var comb = std.crypto.hash.sha2.Sha256.init(.{});
    for (list.items) |t| comb.update(&t.prompt_sha256);
    var dig: [32]u8 = undefined;
    comb.final(&dig);

    return .{
        .allocator = allocator,
        .seed = seed,
        .tasks = try list.toOwnedSlice(allocator),
        .combined_prompt_sha256 = phase4_corpus.digestToHex(dig),
    };
}

// ============================================================================
// 4. Pure-CPU Paired Outcome Evaluator & §9.2-9.3 Gate Check
// ============================================================================

pub const ModelTaskOutcome = struct {
    task_id: []const u8,
    prompt_sha256: [64]u8,
    response_text: []const u8,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    emitted_tokens: usize = 0,
    lower_enc_decode_dispatches: u64 = 0,
};

pub const CapabilityGateThresholds = struct {
    /// §9.2-9.3 aggregate lower 95% CI on `C - N` >= -5.0 pp
    min_aggregate_ci95_lo_pp: f64 = -5.0,
    /// §9.2-9.3 per-category point estimate `C - N` >= -10.0 pp
    min_per_category_diff_pp: f64 = -10.0,
    require_zero_lower_enc_disp: bool = true,
    fail_on_underpowered: bool = false,
};

pub const CategoryCapabilityReport = struct {
    category: CapabilityCategory,
    n_tasks: usize = 0,
    cand_pass: usize = 0,
    cand_rate: f64 = 0.0,
    cand_wilson_95: ?phase5_stats.WilsonCi = null,
    paired: ?phase5_stats.PairedBinaryAccuracyReport = null,
    category_gate_passed: bool = true,
};

pub const CapabilityEvalReport = struct {
    n_tasks: usize,
    has_native: bool,
    cand_aggregate: phase5_stats.ClusteredBinaryReport,
    paired_aggregate: ?phase5_stats.PairedBinaryAccuracyReport,
    per_category: [CapabilityCategory.ALL.len]CategoryCapabilityReport,
    total_lower_enc_decode_dispatches: u64,
    cand_mean_prefill_ms: f64,
    cand_mean_decode_tok_s: f64,
    native_mean_prefill_ms: f64,
    native_mean_decode_tok_s: f64,
    aggregate_ci_passed: bool,
    all_categories_passed: bool,
    lower_enc_passed: bool,
    gate: phase5_stats.IntersectionUnionGateResult,
    combined_prompt_sha256: [64]u8,
};

/// Pure-CPU paired evaluator computing:
/// - Discordant outcomes (`both_pass`, `cand_only`, `nat_only`, `both_fail`)
/// - Aggregate & per-category accuracy + Wilson 95% CIs
/// - Paired group-bootstrap `C - N` (pp) 95% CIs via `phase5_stats.evaluatePairedBinaryAccuracy`
/// - §9.2-9.3 intersection-union gate check (`agg_ci95_lo_pp >= -5.0pp` AND every category `diff_pp >= -10.0pp`).
pub fn evaluateCapabilityOutcomes(
    allocator: std.mem.Allocator,
    tasks: []const CapabilityTask,
    cand_outcomes: []const ModelTaskOutcome,
    native_outcomes_opt: ?[]const ModelTaskOutcome,
    thresholds: CapabilityGateThresholds,
    boot_cfg: phase5_stats.BootstrapConfig,
) !CapabilityEvalReport {
    if (tasks.len == 0) return error.ZeroTasks;
    if (cand_outcomes.len != tasks.len) return error.OutcomeCountMismatch;
    if (native_outcomes_opt) |nat| {
        if (nat.len != tasks.len) return error.OutcomeCountMismatch;
    }

    const bin_all = try allocator.alloc(phase5_stats.BinaryTrial, tasks.len);
    defer allocator.free(bin_all);
    const paired_all = try allocator.alloc(phase5_stats.PairedBinaryTrial, tasks.len);
    defer allocator.free(paired_all);

    var cat_paired_lists: [CapabilityCategory.ALL.len]std.ArrayList(phase5_stats.PairedBinaryTrial) = @splat(.empty);
    defer for (&cat_paired_lists) |*l| l.deinit(allocator);

    var per_cat: [CapabilityCategory.ALL.len]CategoryCapabilityReport = undefined;
    for (CapabilityCategory.ALL) |c| {
        per_cat[c.idx()] = .{ .category = c };
    }

    var tot_low_enc: u64 = 0;
    var c_pref_sum: f64 = 0.0;
    var c_dec_sum: f64 = 0.0;
    var c_emit_sum: usize = 0;
    var n_pref_sum: f64 = 0.0;
    var n_dec_sum: f64 = 0.0;
    var n_emit_sum: usize = 0;

    var comb = std.crypto.hash.sha2.Sha256.init(.{});

    for (tasks, cand_outcomes, 0..) |*t, co, i| {
        if (!std.mem.eql(u8, &t.prompt_sha256, &co.prompt_sha256)) return error.TaskPromptMismatch;
        if (thresholds.require_zero_lower_enc_disp and co.lower_enc_decode_dispatches > 0) {
            return error.LowerEncoderDispatchedInRecGen;
        }
        comb.update(&t.prompt_sha256);

        const c_ok = try verifyTaskResponse(allocator, t, co.response_text);
        bin_all[i] = .{ .trial_id = t.task_id, .group_id = t.group_id, .passed = c_ok };

        const ci = t.category.idx();
        per_cat[ci].n_tasks += 1;
        if (c_ok) per_cat[ci].cand_pass += 1;

        tot_low_enc += co.lower_enc_decode_dispatches;
        c_pref_sum += co.prefill_ms;
        c_dec_sum += co.decode_ms;
        c_emit_sum += co.emitted_tokens;

        if (native_outcomes_opt) |nat| {
            const no = nat[i];
            if (!std.mem.eql(u8, &t.prompt_sha256, &no.prompt_sha256)) return error.TaskPromptMismatch;
            const n_ok = try verifyTaskResponse(allocator, t, no.response_text);
            const pt = phase5_stats.PairedBinaryTrial{
                .trial_id = t.task_id,
                .group_id = t.group_id,
                .native_passed = n_ok,
                .candidate_passed = c_ok,
            };
            paired_all[i] = pt;
            try cat_paired_lists[ci].append(allocator, pt);
            n_pref_sum += no.prefill_ms;
            n_dec_sum += no.decode_ms;
            n_emit_sum += no.emitted_tokens;
        }
    }

    const cand_agg = try phase5_stats.evaluateClusteredBinaryRate(allocator, bin_all, boot_cfg);
    const paired_agg_opt: ?phase5_stats.PairedBinaryAccuracyReport = if (native_outcomes_opt != null)
        try phase5_stats.evaluatePairedBinaryAccuracy(allocator, paired_all, boot_cfg)
    else
        null;

    var all_cats_ok = true;
    for (CapabilityCategory.ALL) |c| {
        const ci = c.idx();
        if (per_cat[ci].n_tasks == 0) continue;
        per_cat[ci].cand_rate = @as(f64, @floatFromInt(per_cat[ci].cand_pass)) / @as(f64, @floatFromInt(per_cat[ci].n_tasks));
        per_cat[ci].cand_wilson_95 = try phase5_stats.wilson95Ci(per_cat[ci].cand_pass, per_cat[ci].n_tasks);
        if (native_outcomes_opt != null and cat_paired_lists[ci].items.len > 0) {
            const c_rep = try phase5_stats.evaluatePairedBinaryAccuracy(allocator, cat_paired_lists[ci].items, boot_cfg);
            per_cat[ci].paired = c_rep;
            per_cat[ci].category_gate_passed = (c_rep.diff_pp >= thresholds.min_per_category_diff_pp);
            if (!per_cat[ci].category_gate_passed) all_cats_ok = false;
        }
    }

    const agg_ci_ok = if (paired_agg_opt) |pa|
        (pa.ci95_lo_pp >= thresholds.min_aggregate_ci95_lo_pp)
    else
        true;
    const low_enc_ok = (!thresholds.require_zero_lower_enc_disp) or (tot_low_enc == 0);

    var comps: [8]phase5_stats.GateComponent = undefined;
    var n_comps: usize = 0;

    if (paired_agg_opt) |pa| {
        comps[n_comps] = .{
            .name = "capability_agg_c_minus_n_ci95_lo_pp",
            .kind = .capability_accuracy,
            .passed = agg_ci_ok,
            .observed_value = pa.diff_pp,
            .threshold_value = thresholds.min_aggregate_ci95_lo_pp,
            .ci_bound = pa.ci95_lo_pp,
            .underpowered = pa.underpowered,
            .required = true,
        };
        n_comps += 1;

        for (CapabilityCategory.ALL) |c| {
            const pc = per_cat[c.idx()];
            if (pc.paired) |cp| {
                comps[n_comps] = .{
                    .name = c.name(),
                    .kind = .capability_accuracy,
                    .passed = pc.category_gate_passed,
                    .observed_value = cp.diff_pp,
                    .threshold_value = thresholds.min_per_category_diff_pp,
                    .ci_bound = cp.ci95_lo_pp,
                    .underpowered = cp.underpowered,
                    .required = true,
                };
                n_comps += 1;
            }
        }
    } else {
        comps[n_comps] = .{
            .name = "capability_cand_standalone_rate",
            .kind = .capability_accuracy,
            .passed = true,
            .observed_value = cand_agg.rate,
            .threshold_value = 0.0,
            .ci_bound = cand_agg.wilson_95.ci95_lo,
            .underpowered = cand_agg.underpowered,
            .required = true,
        };
        n_comps += 1;
    }

    comps[n_comps] = .{
        .name = "recgen_zero_lower_enc_disp",
        .kind = .custom,
        .passed = low_enc_ok,
        .observed_value = @floatFromInt(tot_low_enc),
        .threshold_value = 0.0,
        .ci_bound = 0.0,
        .underpowered = false,
        .required = thresholds.require_zero_lower_enc_disp,
    };
    n_comps += 1;

    const gate_res = try phase5_stats.evaluateIntersectionUnionGate(comps[0..n_comps], .{
        .fail_on_underpowered = thresholds.fail_on_underpowered,
    });

    var dig: [32]u8 = undefined;
    comb.final(&dig);
    const nf: f64 = @floatFromInt(tasks.len);

    return .{
        .n_tasks = tasks.len,
        .has_native = native_outcomes_opt != null,
        .cand_aggregate = cand_agg,
        .paired_aggregate = paired_agg_opt,
        .per_category = per_cat,
        .total_lower_enc_decode_dispatches = tot_low_enc,
        .cand_mean_prefill_ms = c_pref_sum / nf,
        .cand_mean_decode_tok_s = if (c_dec_sum > 0.0) (@as(f64, @floatFromInt(c_emit_sum)) * 1000.0) / c_dec_sum else 0.0,
        .native_mean_prefill_ms = if (native_outcomes_opt != null) n_pref_sum / nf else 0.0,
        .native_mean_decode_tok_s = if (native_outcomes_opt != null and n_dec_sum > 0.0)
            (@as(f64, @floatFromInt(n_emit_sum)) * 1000.0) / n_dec_sum
        else
            0.0,
        .aggregate_ci_passed = agg_ci_ok,
        .all_categories_passed = all_cats_ok,
        .lower_enc_passed = low_enc_ok,
        .gate = gate_res,
        .combined_prompt_sha256 = phase4_corpus.digestToHex(dig),
    };
}

// ============================================================================
// 5. Atomic Phase V Ledger Record Formatter (P5-G7 Capability)
// ============================================================================

pub fn formatCapabilityLedgerRecord(
    allocator: std.mem.Allocator,
    run_id: []const u8,
    utc: []const u8,
    model_label: []const u8,
    partition: phase4_corpus.PartitionKind,
    seed: u64,
    lock_sha_opt: ?[64]u8,
    report: *const CapabilityEvalReport,
) ![]u8 {
    var rec: std.ArrayList(u8) = .empty;
    errdefer rec.deinit(allocator);

    try rec.appendSlice(allocator, "{\"run_id\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, run_id);
    try rec.appendSlice(allocator, ",\"gate\":\"P5-G7\",\"record_kind\":\"g7_capability\",\"utc\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, utc);
    try rec.appendSlice(allocator, ",\"model\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, model_label);
    try rec.appendSlice(allocator, ",\"partition\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, @tagName(partition));
    try rec.print(
        allocator,
        ",\"load_drafter\":false,\"seed\":{d},\"n_tasks\":{d},\"combined_prompt_sha256\":\"{s}\"",
        .{ seed, report.n_tasks, report.combined_prompt_sha256 },
    );
    if (lock_sha_opt) |ls| {
        try rec.print(allocator, ",\"promotion_lock_sha256\":\"{s}\"", .{ls});
    }
    try rec.print(
        allocator,
        ",\"cand_acc\":{d:.6},\"cand_wilson_lo\":{d:.6},\"cand_wilson_hi\":{d:.6},\"lower_enc_disp\":{d},\"cand_prefill_ms\":{d:.2},\"cand_decode_tok_s\":{d:.3}",
        .{
            report.cand_aggregate.rate,
            report.cand_aggregate.wilson_95.ci95_lo,
            report.cand_aggregate.wilson_95.ci95_hi,
            report.total_lower_enc_decode_dispatches,
            report.cand_mean_prefill_ms,
            report.cand_mean_decode_tok_s,
        },
    );
    if (report.paired_aggregate) |pa| {
        try rec.print(
            allocator,
            ",\"native_acc\":{d:.6},\"native_wilson_lo\":{d:.6},\"native_wilson_hi\":{d:.6},\"diff_pp\":{d:.4},\"ci95_lo_pp\":{d:.4},\"ci95_hi_pp\":{d:.4},\"one_sided_95_lo_pp\":{d:.4},\"both_pass\":{d},\"cand_only\":{d},\"nat_only\":{d},\"both_fail\":{d}",
            .{
                pa.native_rate,
                pa.native_wilson_95.ci95_lo,
                pa.native_wilson_95.ci95_hi,
                pa.diff_pp,
                pa.ci95_lo_pp,
                pa.ci95_hi_pp,
                pa.one_sided_95_lo_pp,
                pa.n_both_pass,
                pa.n_cand_only,
                pa.n_native_only,
                pa.n_both_fail,
            },
        );
    }

    try rec.appendSlice(allocator, ",\"categories\":{");
    for (CapabilityCategory.ALL, 0..) |cat, ci| {
        const pc = report.per_category[cat.idx()];
        if (ci > 0) try rec.append(allocator, ',');
        try rec.print(allocator, "\"{s}\":{{\"n\":{d},\"cand_pass\":{d},\"cand_acc\":{d:.6}", .{
            cat.name(),
            pc.n_tasks,
            pc.cand_pass,
            pc.cand_rate,
        });
        if (pc.cand_wilson_95) |cw| {
            try rec.print(allocator, ",\"cand_wilson_lo\":{d:.6},\"cand_wilson_hi\":{d:.6}", .{ cw.ci95_lo, cw.ci95_hi });
        }
        if (pc.paired) |cp| {
            try rec.print(
                allocator,
                ",\"native_acc\":{d:.6},\"diff_pp\":{d:.4},\"ci95_lo_pp\":{d:.4},\"ci95_hi_pp\":{d:.4},\"both_pass\":{d},\"cand_only\":{d},\"nat_only\":{d},\"both_fail\":{d},\"passed\":{}",
                .{
                    cp.native_rate,
                    cp.diff_pp,
                    cp.ci95_lo_pp,
                    cp.ci95_hi_pp,
                    cp.n_both_pass,
                    cp.n_cand_only,
                    cp.n_native_only,
                    cp.n_both_fail,
                    pc.category_gate_passed,
                },
            );
        }
        try rec.append(allocator, '}');
    }
    try rec.print(
        allocator,
        "}},\"gate_passed\":{},\"status\":\"{s}\"}}",
        .{ report.gate.overall_passed, if (report.gate.overall_passed) "PASS" else "FAIL" },
    );

    return rec.toOwnedSlice(allocator);
}

// ============================================================================
// 6. Confirmation Lock Policy & Sequential Metal GPU Harness (`g7_capability`)
// ============================================================================

pub const G7CapabilityCliConfig = struct {
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    native_hint8_rfrt_path: ?[]const u8 = null,
    photon_rfrt_path: ?[]const u8 = null,
    ledger_out_path: []const u8 = DEFAULT_PHASE5_LEDGER_PATH,
    run_id: []const u8 = "p5_g7_capability",
    model_label: []const u8 = "p5_photon",
    partition: phase4_corpus.PartitionKind = .development,
    promotion_lock_path: ?[]const u8 = null,
    /// Optional dev-only task limit (0 = all 240 tasks; MUST be 0 on confirmation!).
    eval_limit: usize = 0,
    max_context_tokens: usize = 2048,
    recall_k: u32 = 16,
    bg_mode: generation.OneSoftmaxBgMode = .hier_adaptive,
    bg_log_w_bias: f32 = 0.0,
    bg_adaptive_top_m: u32 = 32,
    router_mode: generation.SparseRouterMode = .mean_key_q,
    router_refresh_interval: u32 = 16,
    router_inv_temp: f32 = 4.0,
    router_hybrid_alpha: f32 = 0.5,
    router_min_layer_frac: f32 = 0.35,
    use_fused_hint8_decode: bool = true,
    recall_repr_mode: generation.RecallRepresentationMode = .compressed_kv_int8,
    recall_halo_blocks: u32 = 1,
    recall_kv_cache_cap_mib: u32 = 256,
    native_kv_precision: metal.KvPrecision = .f32,
    native_prefill_chunk: usize = 0,
    // Full P5-G2/G3 runtime options forwarded to PHOTON MetalSession
    p5_prefill_mode: generation.session.Phase5PrefillMode = .legacy_swa,
    p5_group_q: u32 = 32,
    p5_swa_w: ?u32 = null,
    p5_pin_sink_blocks: u32 = 1,
    p5_router_mode: generation.session.Phase5RouterMode = .legacy,
    p5_cache_policy: generation.session.Phase5CachePolicy = .recency_ring,
    p5_miss_policy: ?generation.session.CompressedKvMissPolicy = null,
    p5_max_visits: u32 = 256,
    p5_adaptive_k_min: u32 = 0,
    p5_adaptive_k_max: u32 = 0,
    p5_adaptive_mass_thresh: f32 = 0.0,
    p5_query_pool_len: u32 = 8,
    p5_max_bg_nodes: u32 = 64,
    include_assistant_eos: bool = false,
    measurement_mode: []const u8 = "direct_monotonic",
    build_git_sha: ?[]const u8 = null,
    build_flags: ?[]const u8 = null,
    binary_path: ?[]const u8 = null,
    release_lower_enc_weights: bool = false,
    bootstrap_replicates: usize = phase5_stats.DEFAULT_BOOTSTRAP_REPLICATES,
    seed: u64 = DEFAULT_CAPABILITY_SEED,
    thresholds: CapabilityGateThresholds = .{},
    load_drafter: bool = false,
};

pub fn validateG7CapabilityPolicy(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: G7CapabilityCliConfig,
    assets_opt: ?phase5_corpus.ChatAssetHashes,
) !?[64]u8 {
    if (cfg.load_drafter) return error.DrafterMustBeDisabled;
    try validatePhase5LedgerPath(cfg.ledger_out_path);

    if (cfg.partition == .confirmation) {
        if (cfg.eval_limit != 0) return error.ConfirmationSubsetForbidden;
        if (cfg.recall_repr_mode.isDiagnosticOracle() or cfg.router_mode.isDiagnosticOracle()) {
            return error.OracleModeForbiddenOnConfirmation;
        }
        const lock_path = cfg.promotion_lock_path orelse return error.ConfirmationRequiresPromotionLock;
        var lock = try phase5_lock.loadAndVerifyPromotionLockFile(allocator, io, lock_path);
        defer lock.deinit();

        const op = lock.spec.op;
        if (op.load_drafter) return error.DrafterMustBeDisabled;
        try phase5_lock.verifyOptionalBuildIdentity(allocator, io, &lock.spec, cfg.build_git_sha, cfg.build_flags, cfg.binary_path);
        const rt_op: phase5_lock.OperatingPointLock = if (cfg.native_hint8_rfrt_path != null and cfg.photon_rfrt_path == null) blk_nat: {
            var nat_op = op;
            nat_op.load_drafter = cfg.load_drafter;
            nat_op.seed = cfg.seed;
            nat_op.measurement_mode = cfg.measurement_mode;
            nat_op.native_prefill_chunk = std.math.cast(u32, cfg.native_prefill_chunk) orelse return error.InvalidPromotionLock;
            nat_op.include_assistant_eos = cfg.include_assistant_eos;
            break :blk_nat nat_op;
        } else blk_cand: {
            const eff_swa: u32 = cfg.p5_swa_w orelse 128;
            const eff_miss = phase5_lock.resolveEffectiveMissPolicyName(
                cfg.p5_prefill_mode,
                cfg.p5_router_mode,
                cfg.p5_cache_policy,
                cfg.p5_miss_policy,
            );
            const eff_mass_milli = try phase5_lock.encodeAdaptiveMassThresholdMilli(cfg.p5_adaptive_mass_thresh);
            const eff_adaptive_policy = try phase5_lock.resolveAdaptivePolicyName(
                @tagName(cfg.p5_router_mode),
                cfg.p5_adaptive_k_min,
                cfg.p5_adaptive_k_max,
                eff_mass_milli,
            );
            break :blk_cand .{
                .prefill_mode = @tagName(cfg.p5_prefill_mode),
                .decode_mode = "rec_gen",
                .swa_window = eff_swa,
                .block_size = 16,
                .recall_k = cfg.recall_k,
                .adaptive_policy = eff_adaptive_policy,
                .adaptive_k_min = cfg.p5_adaptive_k_min,
                .adaptive_k_max = cfg.p5_adaptive_k_max,
                .adaptive_mass_threshold_milli = eff_mass_milli,
                .router_mode = @tagName(cfg.router_mode),
                .router_refresh_interval = cfg.router_refresh_interval,
                .router_inv_temp_milli = try phase5_lock.roundMilliChecked(cfg.router_inv_temp),
                .router_hybrid_alpha_milli = try phase5_lock.roundMilliChecked(cfg.router_hybrid_alpha),
                .router_min_layer_frac_milli = try phase5_lock.roundMilliChecked(cfg.router_min_layer_frac),
                .bg_mode = @tagName(cfg.bg_mode),
                .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
                .bg_log_w_bias_milli = try phase5_lock.roundMilliChecked(cfg.bg_log_w_bias),
                .recall_repr_mode = @tagName(cfg.recall_repr_mode),
                .recall_halo_blocks = cfg.recall_halo_blocks,
                .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
                .native_kv_precision = @tagName(cfg.native_kv_precision),
                .native_prefill_chunk = std.math.cast(u32, cfg.native_prefill_chunk) orelse return error.InvalidPromotionLock,
                .weight_quantization = "hint8_pc",
                .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
                .recgen_cadence = 4,
                .seed = cfg.seed,
                .measurement_mode = cfg.measurement_mode,
                .load_drafter = cfg.load_drafter,
                .p5_group_q = cfg.p5_group_q,
                .p5_router_mode = @tagName(cfg.p5_router_mode),
                .p5_cache_policy = @tagName(cfg.p5_cache_policy),
                .p5_miss_policy = eff_miss,
                .pinned_sink_blocks = cfg.p5_pin_sink_blocks,
                .max_visited_nodes = cfg.p5_max_visits,
                .max_bg_nodes = cfg.p5_max_bg_nodes,
                .query_pool_len = cfg.p5_query_pool_len,
                .phase5_oracle_mode = "none",
                .include_assistant_eos = cfg.include_assistant_eos,
                .release_lower_enc_weights = cfg.release_lower_enc_weights,
            };
        };
        try phase5_lock.verifyOperatingPointMatchesLock(op, rt_op);
        if (!phase5_lock.matchesExpectedRunId(lock.spec.expected_run_id, cfg.run_id)) return error.RunIdMismatch;
        if (!std.mem.eql(u8, lock.spec.expected_ledger_path, cfg.ledger_out_path)) return error.LedgerPathMismatch;
        if (try phase5_lock.ledgerContainsRunId(allocator, io, cfg.ledger_out_path, cfg.run_id)) {
            return error.DuplicateLedgerRunId;
        }
        if (assets_opt) |assets| {
            if (!std.mem.eql(u8, &lock.spec.tokenizer_sha256, &assets.tokenizer_sha256)) return error.TokenizerHashMismatch;
            if (!std.mem.eql(u8, &lock.spec.tokenizer_config_sha256, &assets.tokenizer_config_sha256)) return error.TokenizerConfigHashMismatch;
            if (!std.mem.eql(u8, &lock.spec.chat_template_sha256, &assets.chat_template_sha256)) return error.ChatTemplateHashMismatch;
        }
        if (cfg.native_hint8_rfrt_path) |npath| {
            const nid = try phase5_lock.computeRfrtIdentity(allocator, io, npath);
            if (!std.mem.eql(u8, &lock.spec.native_rfrt_full_sha256, &nid.full_sha256)) return error.NativeCheckpointFullShaMismatch;
            if (!std.mem.eql(u8, &lock.spec.native_rfrt_manifest_sha256, &nid.manifest_sha256)) return error.NativeCheckpointManifestShaMismatch;
        }
        if (cfg.photon_rfrt_path) |ppath| {
            const pid = try phase5_lock.computeRfrtIdentity(allocator, io, ppath);
            if (!std.mem.eql(u8, &lock.spec.candidate_rfrt_full_sha256, &pid.full_sha256)) return error.CandidateCheckpointFullShaMismatch;
            if (!std.mem.eql(u8, &lock.spec.candidate_rfrt_manifest_sha256, &pid.manifest_sha256)) return error.CandidateCheckpointManifestShaMismatch;
        }
        return lock.canonical_sha256;
    }

    return null;
}

fn greedyArgmaxChecked(logits: []const f32) CapabilityError!u32 {
    if (logits.len == 0) return error.NonFiniteLogits;
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn findAddedTokenId(bpe: *const model.BpeTokenizer, content: []const u8) ?u32 {
    for (bpe.added_tokens) |at| {
        if (std.mem.eql(u8, at.content, content)) return at.id;
    }
    return null;
}

fn isStopToken(tok: u32, eos_opt: ?u32, im_end_opt: ?u32) bool {
    if (eos_opt) |e| if (tok == e) return true;
    if (im_end_opt) |ie| if (tok == ie) return true;
    return false;
}

fn encodeCapabilityPromptQwen38(
    allocator: std.mem.Allocator,
    bpe: *const model.BpeTokenizer,
    user_prompt: []const u8,
) ![]u32 {
    const turns = [_]phase5_corpus.ChatTurn{
        .{ .role = .user, .content = user_prompt },
    };
    var rendered = try phase5_corpus.formatQwen38ChatWithSpans(allocator, &turns, .{
        .enable_thinking = false,
        .preserve_thinking = true,
        .add_generation_prompt = true,
    });
    defer rendered.deinit(allocator);
    return bpe.encodeWithSpans(allocator, rendered.text, rendered.prompt_spans, .{
        .add_bos = false,
        .add_eos = false,
    });
}

fn runNativeCapabilityMetal(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    bpe: *const model.BpeTokenizer,
    tasks: []const CapabilityTask,
    prompt_toks_all: []const []const u32,
    cfg: G7CapabilityCliConfig,
) !struct { outcomes: []ModelTaskOutcome, texts: [][]u8 } {
    var q38_kernels = try qwen38.Qwen38KernelLib.init(device);
    defer q38_kernels.deinit();
    var int8_kernels = try Int8KernelLib.init(device);
    defer int8_kernels.deinit();

    var loaded = try qwen38.loadQ38pToMetal(allocator, io, device, rfrt_path, .{
        .verify_checksum = false,
        .load_hybrid_coarse = false,
        .load_mtp = false,
        .load_vision = false,
        .load_drafter = false,
    });
    defer loaded.deinit();

    var max_seq_need: usize = 0;
    for (tasks, prompt_toks_all) |t, pt| {
        max_seq_need = @max(max_seq_need, pt.len + t.max_new_tokens + 64);
    }
    const pref_chunk: usize = if (cfg.native_prefill_chunk > 0) cfg.native_prefill_chunk else 256;

    var sess = try qwen38.Qwen38MetalSession.init(allocator, device, photon_kernels, &q38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = @max(cfg.max_context_tokens, max_seq_need),
        .max_prefill_chunk = pref_chunk,
        .kv_precision = cfg.native_kv_precision,
        .use_wy_prefill = true,
        .max_verify_tokens = 1,
    });
    defer sess.deinit();

    const outcomes = try allocator.alloc(ModelTaskOutcome, tasks.len);
    errdefer allocator.free(outcomes);
    const texts = try allocator.alloc([]u8, tasks.len);
    var t_init: usize = 0;
    errdefer {
        for (texts[0..t_init]) |s| allocator.free(s);
        allocator.free(texts);
    }

    const eos_opt = bpe.eosId();
    const im_end_opt = findAddedTokenId(bpe, "<|im_end|>");

    for (tasks, prompt_toks_all, 0..) |t, pt, i| {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

        const gen_toks = try allocator.alloc(u32, t.max_new_tokens);
        defer allocator.free(gen_toks);

        sess.reset();
        const t_p0 = nowNs();
        var lg = try sess.prefill(pt);
        const pref_ms = elapsedMs(t_p0);

        const t_d0 = nowNs();
        var n_gen: usize = 0;
        for (0..t.max_new_tokens) |s| {
            const tok = try greedyArgmaxChecked(lg);
            if (isStopToken(tok, eos_opt, im_end_opt)) break;
            gen_toks[s] = tok;
            n_gen = s + 1;
            if (s + 1 < t.max_new_tokens) {
                lg = try sess.decodeStep(tok);
            }
        }
        const dec_ms = elapsedMs(t_d0);
        const decoded = try bpe.decode(allocator, gen_toks[0..n_gen]);
        texts[i] = decoded;
        t_init += 1;

        outcomes[i] = .{
            .task_id = t.task_id,
            .prompt_sha256 = t.prompt_sha256,
            .response_text = decoded,
            .prefill_ms = pref_ms,
            .decode_ms = dec_ms,
            .emitted_tokens = n_gen,
            .lower_enc_decode_dispatches = 0,
        };
    }

    return .{ .outcomes = outcomes, .texts = texts };
}

fn runCandidateCapabilityMetal(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    bpe: *const model.BpeTokenizer,
    tasks: []const CapabilityTask,
    prompt_toks_all: []const []const u32,
    cfg: G7CapabilityCliConfig,
) !struct { outcomes: []ModelTaskOutcome, texts: [][]u8 } {
    var file = try Io.Dir.cwd().openFile(io, rfrt_path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const raw_map = try std.posix.mmap(null, @intCast(stat.size), .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
    defer std.posix.munmap(raw_map);

    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_map);
    defer reader.deinit();
    var gpu_w = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, device, &reader, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var max_seq_need: usize = 0;
    for (tasks, prompt_toks_all) |t, pt| {
        max_seq_need = @max(max_seq_need, pt.len + t.max_new_tokens + 64);
    }

    const eos_opt = bpe.eosId();
    const im_end_opt = findAddedTokenId(bpe, "<|im_end|>");

    var sess = try MetalSession.init(allocator, device, photon_kernels, &gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = @max(cfg.max_context_tokens, max_seq_need),
        .eos_token_id = im_end_opt orelse eos_opt,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = cfg.recall_k,
        .one_softmax_bg_mode = cfg.bg_mode,
        .bg_log_w_bias = cfg.bg_log_w_bias,
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
        .sparse_router_mode = cfg.router_mode,
        .router_seed = cfg.seed,
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp = cfg.router_inv_temp,
        .router_hybrid_alpha = cfg.router_hybrid_alpha,
        .router_min_layer_frac = cfg.router_min_layer_frac,
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .recall_repr_mode = cfg.recall_repr_mode,
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .phase5_prefill_mode = cfg.p5_prefill_mode,
        .prefill_group_q = cfg.p5_group_q,
        .local_swa_window_override = cfg.p5_swa_w,
        .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
        .p5_router_mode = cfg.p5_router_mode,
        .p5_cache_policy = cfg.p5_cache_policy,
        .compressed_kv_miss_policy = cfg.p5_miss_policy,
        .p5_max_visited_nodes = cfg.p5_max_visits,
        .p5_adaptive_k_min = cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = cfg.p5_query_pool_len,
        .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
    });
    defer sess.deinit();

    const outcomes = try allocator.alloc(ModelTaskOutcome, tasks.len);
    errdefer allocator.free(outcomes);
    const texts = try allocator.alloc([]u8, tasks.len);
    var t_init: usize = 0;
    errdefer {
        for (texts[0..t_init]) |s| allocator.free(s);
        allocator.free(texts);
    }

    for (tasks, prompt_toks_all, 0..) |t, pt, i| {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

        const gen_toks = try allocator.alloc(u32, t.max_new_tokens);
        defer allocator.free(gen_toks);

        sess.gpu_stats.reset();
        const t_p0 = nowNs();
        try sess.prefill(pt);
        const pref_ms = elapsedMs(t_p0);
        if (i + 1 == tasks.len and (cfg.release_lower_enc_weights or tasks.len == 1)) {
            _ = sess.releaseLowerEncodersAndWeights(&gpu_w);
        } else {
            _ = sess.releaseLowerEncoders();
        }

        const low_before = sess.gpu_stats.lower_encoder_decode_dispatches;
        const t_d0 = nowNs();
        var n_gen: usize = 0;
        for (0..t.max_new_tokens) |s| {
            const lg = try sess.nextLogits();
            const tok = try greedyArgmaxChecked(lg);
            if (isStopToken(tok, eos_opt, im_end_opt)) break;
            gen_toks[s] = tok;
            n_gen = s + 1;
            if (s + 1 < t.max_new_tokens) {
                _ = try sess.stepForcedToken(tok);
            }
        }
        const dec_ms = elapsedMs(t_d0);
        const decoded = try bpe.decode(allocator, gen_toks[0..n_gen]);
        texts[i] = decoded;
        t_init += 1;

        outcomes[i] = .{
            .task_id = t.task_id,
            .prompt_sha256 = t.prompt_sha256,
            .response_text = decoded,
            .prefill_ms = pref_ms,
            .decode_ms = dec_ms,
            .emitted_tokens = n_gen,
            .lower_enc_decode_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches -| low_before,
        };
    }

    return .{ .outcomes = outcomes, .texts = texts };
}

/// CLI entrypoint for `--phase5-mode g7_capability`:
/// Evaluates Native and PHOTON candidate SEQUENTIALLY (never resident in UMA simultaneously!),
/// strictly `load_drafter = false`, forwarding all P5-G2/G3 runtime options, enforcing
/// `phase5_promotion_lock.json` on confirmation, and appending atomically to the Phase V ledger.
pub fn runG7CapabilityCli(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: G7CapabilityCliConfig,
    out: *Io.Writer,
) !void {
    if (cfg.native_hint8_rfrt_path == null and cfg.photon_rfrt_path == null) {
        return error.NoModelConfigured;
    }

    const assets = try phase5_corpus.hashQwen38TokenizerAssets(allocator, io, cfg.hf_dir);
    const lock_sha_opt = try validateG7CapabilityPolicy(allocator, io, cfg, assets);

    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();

    var suite = try buildCapabilityTaskSuite(allocator, cfg.seed);
    defer suite.deinit();

    const active_tasks: []const CapabilityTask = if (cfg.eval_limit > 0 and cfg.eval_limit < suite.tasks.len)
        suite.tasks[0..cfg.eval_limit]
    else
        suite.tasks;

    // Pre-tokenize all prompts once using exact Qwen3.8 v2 native template
    var prompt_toks = try allocator.alloc([]u32, active_tasks.len);
    var pt_init: usize = 0;
    defer {
        for (prompt_toks[0..pt_init]) |sl| allocator.free(sl);
        allocator.free(prompt_toks);
    }
    for (active_tasks, 0..) |t, i| {
        prompt_toks[i] = try encodeCapabilityPromptQwen38(allocator, &bpe, t.user_prompt);
        pt_init += 1;
    }
    const prompt_toks_const = try allocator.alloc([]const u32, prompt_toks.len);
    defer allocator.free(prompt_toks_const);
    for (prompt_toks, 0..) |sl, i| prompt_toks_const[i] = sl;

    var ts_buf: [32]u8 = undefined;
    const utc = utcNowIso8601(&ts_buf);

    try out.print(
        "\n=== REFRACT Phase V P5-G7 Deterministic Capability Suite | run_id={s} | part={s} | tasks={d} | load_drafter=false | p5_prefill={s} p5_router={s} p5_cache={s} ===\n",
        .{
            cfg.run_id,
            @tagName(cfg.partition),
            active_tasks.len,
            @tagName(cfg.p5_prefill_mode),
            @tagName(cfg.p5_router_mode),
            @tagName(cfg.p5_cache_policy),
        },
    );
    try out.flush();

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    // 1. SEQUENTIAL Phase A: Run Native 27B and completely release its UMA weights before loading PHOTON!
    var nat_outcomes_opt: ?[]ModelTaskOutcome = null;
    var nat_texts_opt: ?[][]u8 = null;
    defer {
        if (nat_outcomes_opt) |o| allocator.free(o);
        if (nat_texts_opt) |ts| {
            for (ts) |s| allocator.free(s);
            allocator.free(ts);
        }
    }

    if (cfg.native_hint8_rfrt_path) |npath| {
        const nr = try runNativeCapabilityMetal(allocator, io, &device, &photon_kernels, npath, &bpe, active_tasks, prompt_toks_const, cfg);
        nat_outcomes_opt = nr.outcomes;
        nat_texts_opt = nr.texts;
        var n_pass: usize = 0;
        for (active_tasks, nr.outcomes) |*t, no| {
            if (try verifyTaskResponse(allocator, t, no.response_text)) n_pass += 1;
        }
        const nw = try phase5_stats.wilson95Ci(n_pass, active_tasks.len);
        try out.print(
            "  [Native 27B] acc={d}/{d} ({d:.1}%, Wilson 95% CI=[{d:.1}%, {d:.1}%]) — weights released from UMA\n",
            .{ n_pass, active_tasks.len, nw.rate * 100.0, nw.ci95_lo * 100.0, nw.ci95_hi * 100.0 },
        );
        try out.flush();
    }

    // 2. SEQUENTIAL Phase B: Load PHOTON candidate alone in UMA and evaluate identical prompts!
    const ppath = cfg.photon_rfrt_path orelse return;
    const cand_run = try runCandidateCapabilityMetal(allocator, io, &device, &photon_kernels, ppath, &bpe, active_tasks, prompt_toks_const, cfg);
    defer {
        allocator.free(cand_run.outcomes);
        for (cand_run.texts) |s| allocator.free(s);
        allocator.free(cand_run.texts);
    }

    var eff_thresh = cfg.thresholds;
    if (cfg.partition == .confirmation) eff_thresh.fail_on_underpowered = true;

    const report = try evaluateCapabilityOutcomes(
        allocator,
        active_tasks,
        cand_run.outcomes,
        nat_outcomes_opt,
        eff_thresh,
        .{
            .replicates = cfg.bootstrap_replicates,
            .seed = cfg.seed,
        },
    );

    try out.print(
        "  [{s}] acc={d}/{d} ({d:.1}%, Wilson 95% CI=[{d:.1}%, {d:.1}%]) | low_enc={d} | {s}\n",
        .{
            cfg.model_label,
            report.cand_aggregate.successes,
            report.n_tasks,
            report.cand_aggregate.rate * 100.0,
            report.cand_aggregate.wilson_95.ci95_lo * 100.0,
            report.cand_aggregate.wilson_95.ci95_hi * 100.0,
            report.total_lower_enc_decode_dispatches,
            if (report.gate.overall_passed) "PASS" else "FAIL",
        },
    );
    if (report.paired_aggregate) |pa| {
        try out.print(
            "    paired C-N={d:.2}pp [95%CI {d:.2}..{d:.2}pp] | both_pass={d} cand_only={d} nat_only={d} both_fail={d}\n",
            .{ pa.diff_pp, pa.ci95_lo_pp, pa.ci95_hi_pp, pa.n_both_pass, pa.n_cand_only, pa.n_native_only, pa.n_both_fail },
        );
    }
    for (CapabilityCategory.ALL) |cat| {
        const pc = report.per_category[cat.idx()];
        if (pc.n_tasks == 0) continue;
        if (pc.paired) |cp| {
            try out.print(
                "    cat {s: <22}: cand={d:.1}% nat={d:.1}% C-N={d:.2}pp [95%CI {d:.2}..{d:.2}pp] ({s})\n",
                .{ cat.name(), pc.cand_rate * 100.0, cp.native_rate * 100.0, cp.diff_pp, cp.ci95_lo_pp, cp.ci95_hi_pp, if (pc.category_gate_passed) "PASS" else "FAIL" },
            );
        } else {
            try out.print("    cat {s: <22}: cand={d}/{d} ({d:.1}%)\n", .{ cat.name(), pc.cand_pass, pc.n_tasks, pc.cand_rate * 100.0 });
        }
    }

    const rec_line = try formatCapabilityLedgerRecord(
        allocator,
        cfg.run_id,
        utc,
        cfg.model_label,
        cfg.partition,
        cfg.seed,
        lock_sha_opt,
        &report,
    );
    defer allocator.free(rec_line);

    try phase5_lock.appendLedgerLineAtomic(
        allocator,
        io,
        cfg.ledger_out_path,
        rec_line,
        cfg.partition == .confirmation,
    );
    try out.flush();
}
