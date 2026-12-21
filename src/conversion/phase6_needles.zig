const std = @import("std");
const model = @import("../model/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const phase4_corpus = @import("phase4_corpus.zig");
const phase5_corpus = @import("phase5_corpus.zig");
const phase6_corpus = @import("phase6_corpus.zig");
const phase6_stats = @import("phase6_stats.zig");

const MetalSession = metal.MetalSession;

pub const PHASE6_NEEDLE_GENERATOR_VERSION: []const u8 = "phase6_hard_needles_v1";
pub const DEFAULT_DEV_SEED: u64 = 2026_1218_0601;
pub const DEFAULT_PHASE7_DEV_SEED: u64 = 2026_1221_0707;
pub const DEFAULT_HOLDOUT_SEED: u64 = 2026_1218_9907;
pub const PHASE7_SUPPORTED_PROMPT_LENS = [_]usize{ 2048, 4096, 16384, 32768, 65536, 131072 };

/// Required minimum trial counts per context length.
pub const MIN_TRIALS_SHORT_MID: usize = 96; // 2K, 4K, 16K, 32K
pub const MIN_TRIALS_LONG: usize = 48; // 64K, 128K

pub const NeedleError = error{
    ProtectedHistoricalPath,
    NeedleInsideSinkBlock,
    NeedleInsideLocalWindow,
    NeedleInDecodeGapOrIneligible,
    EmptyRequiredBlocks,
    ZeroTrials,
    EmptyHaystackPool,
    ContextTooSmallForPlacement,
    InsufficientTrialCount,
    InvalidBlockSize,
    InvalidQueriesPerPrefix,
    NegativeControlLeakDetected,
    NegativeControlRecallActive,
    DrafterMustBeDisabled,
    NonFiniteLogits,
    LowerEncoderDispatchedInDecode,
};

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn elapsedMs(t0: i128) f64 {
    return @as(f64, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
}

/// Exact eligible recall block count matching `photon_runtime.zig`:
/// `elig_blocks = floor(max(0, floor(t / B) * B - W) / B)`.
pub fn eligibleRecallBlockCount(cur_block: usize, block_size: usize, swa_window: usize) usize {
    if (block_size == 0) return 0;
    const block_start = cur_block * block_size;
    if (block_start <= swa_window) return 0;
    return (block_start - swa_window) / block_size;
}

pub const NeedleCategory = enum(u8) {
    single_opaque,
    multi_needle_spread,
    multi_hop_spread,
    adversarial_distractors,
    paraphrase_semantic,
    code_namespace,
    aggregation_math,
    multilingual_utf8,

    pub const ALL = [_]NeedleCategory{
        .single_opaque,
        .multi_needle_spread,
        .multi_hop_spread,
        .adversarial_distractors,
        .paraphrase_semantic,
        .code_namespace,
        .aggregation_math,
        .multilingual_utf8,
    };

    pub fn idx(self: NeedleCategory) usize {
        return @intFromEnum(self);
    }
};

pub const DistanceStratum = enum(u8) {
    far,
    mid,
    near,

    pub const ALL = [_]DistanceStratum{ .far, .mid, .near };

    pub fn idx(self: DistanceStratum) usize {
        return @intFromEnum(self);
    }
};

pub const QueryStyle = enum(u8) {
    concise_colon,
    structured_kv,
    verbose_instruction,
    bracket_delimiter,

    pub const ALL = [_]QueryStyle{
        .concise_colon,
        .structured_kv,
        .verbose_instruction,
        .bracket_delimiter,
    };
};

pub const StraddleTarget = enum(u8) {
    intra_block,
    straddle_boundary,
};

pub const TokenSpan = struct {
    start_tok: usize,
    end_tok: usize,

    pub fn blockRange(self: TokenSpan, block_size: usize) struct { first: u32, last_incl: u32 } {
        std.debug.assert(self.end_tok > self.start_tok and block_size > 0);
        return .{
            .first = @intCast(self.start_tok / block_size),
            .last_incl = @intCast((self.end_tok - 1) / block_size),
        };
    }

    pub fn straddlesBlock(self: TokenSpan, block_size: usize) bool {
        if (self.end_tok <= self.start_tok or block_size == 0) return false;
        return (self.start_tok / block_size) != ((self.end_tok - 1) / block_size);
    }
};

pub const NeedleRecord = struct {
    full_span: TokenSpan,
    key_span: TokenSpan,
    value_span: TokenSpan,
    stratum: DistanceStratum,
    value_straddles_block: bool,
};

pub const DistractorRecord = struct {
    span: TokenSpan,
    relative_pos: enum(u8) { before_first, between_needles, after_last },
};

/// Single canonical haystack source document (drawn exclusively from `phase6_dev` or `phase6_holdout`).
pub const HaystackSourceDoc = struct {
    source_group_id: []const u8,
    domain: phase6_corpus.Phase6Domain,
    tokens: []const u32,
};

/// Encoder abstraction so the generator works identically with real `BpeTokenizer` and fast CPU tests.
pub const TextEncoder = union(enum) {
    bpe: *const model.BpeTokenizer,
    /// Deterministic whitespace/word hash tokenizer for fast unit tests without 27B assets.
    synthetic_word: struct { vocab_mod: u32 = 65000 },

    pub fn encodeNoSpecial(self: TextEncoder, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        switch (self) {
            .bpe => |b| return try b.encodeNoSpecial(allocator, text),
            .synthetic_word => |sw| {
                var out: std.ArrayList(u32) = .empty;
                errdefer out.deinit(allocator);
                var i: usize = 0;
                while (i < text.len) {
                    // Split into small 3-6 byte / word chunks so token lengths closely mimic BPE.
                    while (i < text.len and (text[i] == ' ' or text[i] == '\t')) : (i += 1) {}
                    if (i >= text.len) break;
                    const start = i;
                    if (text[i] == '\n') {
                        i += 1;
                    } else {
                        while (i < text.len and text[i] != ' ' and text[i] != '\t' and text[i] != '\n' and (i - start) < 6) : (i += 1) {}
                    }
                    const h = std.hash.Wyhash.hash(0x123456789abcdef0, text[start..i]);
                    try out.append(allocator, @intCast(100 + (h % sw.vocab_mod)));
                }
                if (out.items.len == 0) try out.append(allocator, 100);
                return try out.toOwnedSlice(allocator);
            },
        }
    }

    pub fn encodeTemplateSegment(self: TextEncoder, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        switch (self) {
            .bpe => |b| {
                const span = [_]model.tokenizer.PromptSpan{.{
                    .start = 0,
                    .len = text.len,
                    .origin = .template,
                }};
                return try b.encodeWithSpans(allocator, text, &span, .{ .add_bos = false, .add_eos = false });
            },
            .synthetic_word => return try self.encodeNoSpecial(allocator, text),
        }
    }
};

// ============================================================================
// 1. Opaque Cryptographic-Style PRNG Nonce Generator (Zero Static Animal Tags)
// ============================================================================

const CROCKFORD_ALPHA = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"; // 32 unambiguous chars
const HEX_UPPER = "0123456789ABCDEF";

/// Generates an opaque alphanumeric nonce `XXXX-XXXX-XXXX` (60 bits of entropy, disjoint across seeds/partitions).
pub fn generateOpaqueNonce(buf: *[14]u8, seed: u64, partition: phase6_corpus.Phase6Partition, prompt_len: usize, trial_id: usize, slot: usize) []const u8 {
    var st = splitMix64(seed ^ (@as(u64, @intFromEnum(partition)) *% 0x9e3779b97f4a7c15));
    st = splitMix64(st ^ @as(u64, prompt_len));
    st = splitMix64(st ^ (@as(u64, trial_id) *% 0xbf58476d1ce4e5b9));
    st = splitMix64(st ^ (@as(u64, slot) *% 0x94d049bb133111eb));

    var p: usize = 0;
    for (0..12) |k| {
        if (k == 4 or k == 8) {
            buf[p] = '-';
            p += 1;
        }
        if (k % 4 == 0) st = splitMix64(st +% k);
        buf[p] = CROCKFORD_ALPHA[@intCast((st >> @intCast((k % 4) * 5)) & 31)];
        p += 1;
    }
    return buf[0..14];
}

/// Generates a near-duplicate decoy key by mutating 1-2 characters of an existing key.
pub fn mutateNearDuplicateKey(out: []u8, src: []const u8, salt: u64) []const u8 {
    const n = @min(out.len, src.len);
    @memcpy(out[0..n], src[0..n]);
    var st = splitMix64(salt);
    var mutated: usize = 0;
    for (0..n) |i| {
        if (out[i] == '-' or out[i] == ':' or out[i] == '_') continue;
        if (i == n - 1 or (mutated == 0 and (st & 3) == 0)) {
            const idx = std.mem.indexOfScalar(u8, CROCKFORD_ALPHA, out[i]) orelse 0;
            const shift: usize = 1 + @as(usize, @intCast((st >> 8) % 31));
            out[i] = CROCKFORD_ALPHA[(idx + shift) % CROCKFORD_ALPHA.len];
            mutated += 1;
            st = splitMix64(st);
            if (mutated >= 2) break;
        }
    }
    if (mutated == 0 and n > 0) {
        out[n - 1] = if (out[n - 1] == 'Z') 'A' else 'Z';
    }
    return out[0..n];
}

pub fn generateHexTag(buf: *[10]u8, seed: u64, salt: u64) []const u8 {
    const st = splitMix64(seed ^ salt);
    buf[0] = '0';
    buf[1] = 'x';
    for (0..8) |i| {
        buf[2 + i] = HEX_UPPER[@intCast((st >> @intCast(i * 4)) & 15)];
    }
    return buf[0..10];
}

// ============================================================================
// 2. Hard Needle Trial Structure & Strict Placement Validator
// ============================================================================

pub const HardNeedleTrial = struct {
    trial_id: usize,
    category: NeedleCategory,
    primary_stratum: DistanceStratum,
    query_style: QueryStyle,
    straddle_target: StraddleTarget,
    /// Canonical haystack document group ID (shared by distinct queries over the same prefix!).
    source_group_id: []u8,
    haystack_domain: phase6_corpus.Phase6Domain,
    prefix_group_idx: usize,
    query_variant_idx: usize,
    prompt_tokens: []u32,
    prompt_sha256: [64]u8,
    expected_answer: []u8,
    needles: []NeedleRecord,
    distractors: []DistractorRecord,
    required_blocks: []u32,
    key_blocks: []u32,
    value_blocks: []u32,
    eligible_blocks_at_end: usize,
    pinned_sink_blocks: usize,
    swa_window: usize,
    block_size: usize,
    any_value_straddles: bool,

    pub fn deinit(self: *HardNeedleTrial, allocator: std.mem.Allocator) void {
        allocator.free(self.source_group_id);
        allocator.free(self.prompt_tokens);
        allocator.free(self.expected_answer);
        allocator.free(self.needles);
        allocator.free(self.distractors);
        allocator.free(self.required_blocks);
        allocator.free(self.key_blocks);
        allocator.free(self.value_blocks);
    }
};

pub const HardNeedleSuiteConfig = struct {
    partition: phase6_corpus.Phase6Partition = .dev,
    seed: u64 = DEFAULT_DEV_SEED,
    prompt_len: usize = 15360,
    num_trials: usize = MIN_TRIALS_SHORT_MID,
    swa_window: usize = 512,
    block_size: usize = 16,
    pinned_sink_blocks: usize = 1,
    /// Number of distinct queries emitted per shared prefix (1 = all distinct docs; 2-3 tests
    /// prefix-shared multi-query clustering with identical `source_group_id`).
    queries_per_prefix: usize = 2,
    /// Enforce Phase VI minimum trial counts (96 for <=32K, 48 for >=64K). Set false only in tiny unit tests.
    enforce_min_trials: bool = true,
};

pub const HardNeedleSuite = struct {
    trials: []HardNeedleTrial,
    suite_sha256: [64]u8,
    straddling_trial_count: usize,
    non_straddling_trial_count: usize,
    unique_source_groups: usize,

    pub fn deinit(self: *HardNeedleSuite, allocator: std.mem.Allocator) void {
        for (self.trials) |*t| t.deinit(allocator);
        allocator.free(self.trials);
    }
};

fn addUniqueSortedBlocks(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(u32),
    span: TokenSpan,
    block_size: usize,
    pinned_sink_blocks: usize,
    elig_blocks: usize,
    prompt_len: usize,
    swa_window: usize,
) (NeedleError || std.mem.Allocator.Error)!void {
    if (span.end_tok <= span.start_tok) return error.EmptyRequiredBlocks;
    if (span.start_tok < pinned_sink_blocks * block_size) return error.NeedleInsideSinkBlock;
    if (span.end_tok >= prompt_len - swa_window) return error.NeedleInsideLocalWindow;

    const br = span.blockRange(block_size);
    var b: u32 = br.first;
    while (b <= br.last_incl) : (b += 1) {
        if (b < pinned_sink_blocks) return error.NeedleInsideSinkBlock;
        if (b >= elig_blocks) return error.NeedleInDecodeGapOrIneligible;
        var exists = false;
        for (list.items) |prev| {
            if (prev == b) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            try list.append(allocator, b);
        }
    }
}

/// Strictly validates ALL placement invariants for a generated trial:
/// 1. Every needle token satisfies `pinned_sink_blocks * B <= start_tok < end_tok < prompt_len - W`.
/// 2. Every covered block `b` satisfies `pinned_sink_blocks <= b < elig_blocks(prompt_len - 1)`
///    (excluding both pinned sink block 0 AND decode mid-block gap `G_t`).
/// 3. Deduplicates and sorts `required_blocks`, `key_blocks`, `value_blocks`.
pub fn validateAndExtractRequiredBlocks(
    allocator: std.mem.Allocator,
    needles: []const NeedleRecord,
    prompt_len: usize,
    block_size: usize,
    swa_window: usize,
    pinned_sink_blocks: usize,
) !struct {
    required_blocks: []u32,
    key_blocks: []u32,
    value_blocks: []u32,
    elig_blocks: usize,
    any_value_straddles: bool,
} {
    if (block_size == 0) return error.InvalidBlockSize;
    if (prompt_len <= swa_window + (pinned_sink_blocks + 4) * block_size) {
        return error.ContextTooSmallForPlacement;
    }
    const elig_blocks = eligibleRecallBlockCount((prompt_len - 1) / block_size, block_size, swa_window);
    if (elig_blocks <= pinned_sink_blocks) return error.ContextTooSmallForPlacement;

    var req: std.ArrayList(u32) = .empty;
    errdefer req.deinit(allocator);
    var key_b: std.ArrayList(u32) = .empty;
    errdefer key_b.deinit(allocator);
    var val_b: std.ArrayList(u32) = .empty;
    errdefer val_b.deinit(allocator);

    var any_straddle = false;
    for (needles) |nr| {
        try addUniqueSortedBlocks(allocator, &req, nr.full_span, block_size, pinned_sink_blocks, elig_blocks, prompt_len, swa_window);
        try addUniqueSortedBlocks(allocator, &key_b, nr.key_span, block_size, pinned_sink_blocks, elig_blocks, prompt_len, swa_window);
        try addUniqueSortedBlocks(allocator, &val_b, nr.value_span, block_size, pinned_sink_blocks, elig_blocks, prompt_len, swa_window);
        if (nr.value_span.straddlesBlock(block_size)) any_straddle = true;
    }
    if (req.items.len == 0) return error.EmptyRequiredBlocks;

    std.mem.sort(u32, req.items, {}, std.sort.asc(u32));
    std.mem.sort(u32, key_b.items, {}, std.sort.asc(u32));
    std.mem.sort(u32, val_b.items, {}, std.sort.asc(u32));

    return .{
        .required_blocks = try req.toOwnedSlice(allocator),
        .key_blocks = try key_b.toOwnedSlice(allocator),
        .value_blocks = try val_b.toOwnedSlice(allocator),
        .elig_blocks = elig_blocks,
        .any_value_straddles = any_straddle,
    };
}

fn appendDocSliceCycled(
    allocator: std.mem.Allocator,
    dst: *std.ArrayList(u32),
    src_tokens: []const u32,
    cursor: *usize,
    count: usize,
) !void {
    if (count == 0 or src_tokens.len == 0) return;
    var rem = count;
    while (rem > 0) {
        const off = cursor.* % src_tokens.len;
        const take = @min(rem, src_tokens.len - off);
        try dst.appendSlice(allocator, src_tokens[off .. off + take]);
        cursor.* += take;
        rem -= take;
    }
}

const BuiltNeedleFact = struct {
    prefix_text: []u8,
    key_text: []u8,
    mid_text: []u8,
    value_text: []u8,
    tail_text: []u8,
    stratum: DistanceStratum,

    fn deinit(self: *BuiltNeedleFact, allocator: std.mem.Allocator) void {
        allocator.free(self.prefix_text);
        allocator.free(self.key_text);
        allocator.free(self.mid_text);
        allocator.free(self.value_text);
        allocator.free(self.tail_text);
    }
};

fn formatQueryByStyle(
    allocator: std.mem.Allocator,
    style: QueryStyle,
    question: []const u8,
) ![]u8 {
    return switch (style) {
        .concise_colon => try std.fmt.allocPrint(allocator, "\n\nQuestion: {s}\nReply with ONLY the exact value.\nAnswer:", .{question}),
        .structured_kv => try std.fmt.allocPrint(allocator, "\n\n---\n[EXTRACTION_REQUEST]\nQUERY={s}\nFORMAT=EXACT_VALUE_ONLY\nOUTPUT=", .{question}),
        .verbose_instruction => try std.fmt.allocPrint(
            allocator,
            "\n\n### Final Verification Request\nCarefully locate the active record in the preceding document archive and ignore revoked or near-duplicate entries. {s}\nDo not explain your reasoning; output only the exact requested value.\nFinal Answer:",
            .{question},
        ),
        .bracket_delimiter => try std.fmt.allocPrint(allocator, "\n\n<<QUERY>> {s} <</QUERY>>\n<<EXACT_ANSWER>>", .{question}),
    };
}

/// Generates a full hard Phase VI needle suite (`>=96` trials for <=32K, `>=48` for >=64K) using
/// real multi-domain haystack documents from `phase6_dev` (or `phase6_holdout`).
pub fn generateHardNeedleSuite(
    allocator: std.mem.Allocator,
    encoder: TextEncoder,
    haystack_docs: []const HaystackSourceDoc,
    cfg: HardNeedleSuiteConfig,
) !HardNeedleSuite {
    if (cfg.num_trials == 0) return error.ZeroTrials;
    if (haystack_docs.len == 0) return error.EmptyHaystackPool;
    if (cfg.block_size == 0) return error.InvalidBlockSize;
    if (cfg.queries_per_prefix == 0 or cfg.queries_per_prefix > 4) return error.InvalidQueriesPerPrefix;
    if (cfg.enforce_min_trials) {
        const min_req = if (cfg.prompt_len >= 65536) MIN_TRIALS_LONG else MIN_TRIALS_SHORT_MID;
        if (cfg.num_trials < min_req) return error.InsufficientTrialCount;
    }

    const elig_blocks = eligibleRecallBlockCount((cfg.prompt_len - 1) / cfg.block_size, cfg.block_size, cfg.swa_window);
    const min_valid_tok = cfg.pinned_sink_blocks * cfg.block_size;
    const max_valid_tok = @min(cfg.prompt_len -| cfg.swa_window, elig_blocks * cfg.block_size);
    if (max_valid_tok <= min_valid_tok + 16 * cfg.block_size) {
        return error.ContextTooSmallForPlacement;
    }

    // Official Qwen3.8 chat prefix & suffix via `formatQwen38ChatWithSpans` (no hardcoded tags).
    const dummy_turns = [_]phase5_corpus.ChatTurn{
        .{ .role = .user, .content = "PLACEHOLDER_BODY" },
    };
    var rendered_template = try phase5_corpus.formatQwen38ChatWithSpans(allocator, &dummy_turns, .{
        .enable_thinking = false,
        .add_generation_prompt = true,
    });
    defer rendered_template.deinit(allocator);
    const marker_pos = std.mem.indexOf(u8, rendered_template.text, "PLACEHOLDER_BODY") orelse unreachable;
    const chat_prefix_str = rendered_template.text[0..marker_pos];
    const chat_suffix_str = rendered_template.text[marker_pos + "PLACEHOLDER_BODY".len ..];

    const chat_prefix_toks = try encoder.encodeTemplateSegment(allocator, chat_prefix_str);
    defer allocator.free(chat_prefix_toks);
    const chat_suffix_toks = try encoder.encodeTemplateSegment(allocator, chat_suffix_str);
    defer allocator.free(chat_suffix_toks);

    const trials = try allocator.alloc(HardNeedleTrial, cfg.num_trials);
    var t_init: usize = 0;
    errdefer {
        for (trials[0..t_init]) |*t| t.deinit(allocator);
        allocator.free(trials);
    }

    var suite_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var straddle_cnt: usize = 0;
    var non_straddle_cnt: usize = 0;
    var uniq_groups = std.StringHashMap(void).init(allocator);
    defer uniq_groups.deinit();

    for (0..cfg.num_trials) |ti| {
        const prefix_group_idx = ti / cfg.queries_per_prefix;
        const query_variant_idx = ti % cfg.queries_per_prefix;
        const doc = haystack_docs[prefix_group_idx % haystack_docs.len];

        const cat = NeedleCategory.ALL[ti % NeedleCategory.ALL.len];
        const primary_stratum = DistanceStratum.ALL[(ti / NeedleCategory.ALL.len + ti) % DistanceStratum.ALL.len];
        const qstyle = QueryStyle.ALL[(ti / 3) % QueryStyle.ALL.len];
        const straddle_target: StraddleTarget = if ((ti % 2) == 0) .straddle_boundary else .intra_block;

        var facts: std.ArrayList(BuiltNeedleFact) = .empty;
        defer {
            for (facts.items) |*f| f.deinit(allocator);
            facts.deinit(allocator);
        }
        var dist_texts: std.ArrayList([]u8) = .empty;
        defer {
            for (dist_texts.items) |dt| allocator.free(dt);
            dist_texts.deinit(allocator);
        }

        var key1_buf: [14]u8 = undefined;
        var val1_buf: [14]u8 = undefined;
        var key2_buf: [14]u8 = undefined;
        var val2_buf: [14]u8 = undefined;
        var key3_buf: [14]u8 = undefined;
        var val3_buf: [14]u8 = undefined;
        var decoy1_buf: [14]u8 = undefined;
        var decoy2_buf: [14]u8 = undefined;
        var decoy3_buf: [14]u8 = undefined;
        var dval1_buf: [14]u8 = undefined;
        var dval2_buf: [14]u8 = undefined;
        var dval3_buf: [14]u8 = undefined;

        const key1 = generateOpaqueNonce(&key1_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 1);
        const val1 = generateOpaqueNonce(&val1_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 2);
        const key2 = generateOpaqueNonce(&key2_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 3);
        const val2 = generateOpaqueNonce(&val2_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 4);
        const key3 = generateOpaqueNonce(&key3_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 5);
        const val3 = generateOpaqueNonce(&val3_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 6);

        const decoy_key1 = mutateNearDuplicateKey(&decoy1_buf, key1, cfg.seed ^ ti ^ 101);
        const decoy_key2 = mutateNearDuplicateKey(&decoy2_buf, key1, cfg.seed ^ ti ^ 202);
        const decoy_key3 = mutateNearDuplicateKey(&decoy3_buf, key1, cfg.seed ^ ti ^ 303);
        const dval1 = generateOpaqueNonce(&dval1_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 7);
        const dval2 = generateOpaqueNonce(&dval2_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 8);
        const dval3 = generateOpaqueNonce(&dval3_buf, cfg.seed, cfg.partition, cfg.prompt_len, ti, 9);

        var expected_answer: []u8 = undefined;
        var question_text: []u8 = undefined;

        switch (cat) {
            .single_opaque => {
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[ARCHIVE_ENTRY "),
                    .key_text = try allocator.dupe(u8, key1),
                    .mid_text = try allocator.dupe(u8, "] active_token="),
                    .value_text = try allocator.dupe(u8, val1),
                    .tail_text = try allocator.dupe(u8, " status=ACTIVE\n"),
                    .stratum = primary_stratum,
                });
                expected_answer = try allocator.dupe(u8, val1);
                question_text = try std.fmt.allocPrint(allocator, "What is the active_token for ARCHIVE_ENTRY {s}?", .{key1});
            },
            .multi_needle_spread => {
                // Spread across DISTINCT distant strata (far + mid, or far + mid + near)!
                const use_three = ((ti / NeedleCategory.ALL.len) % 2) == 1;
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[SHARD_A "),
                    .key_text = try allocator.dupe(u8, key1),
                    .mid_text = try allocator.dupe(u8, "] code="),
                    .value_text = try allocator.dupe(u8, val1),
                    .tail_text = try allocator.dupe(u8, "\n"),
                    .stratum = .far,
                });
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[SHARD_B "),
                    .key_text = try allocator.dupe(u8, key2),
                    .mid_text = try allocator.dupe(u8, "] code="),
                    .value_text = try allocator.dupe(u8, val2),
                    .tail_text = try allocator.dupe(u8, "\n"),
                    .stratum = .mid,
                });
                if (use_three) {
                    try facts.append(allocator, .{
                        .prefix_text = try allocator.dupe(u8, "\n[SHARD_C "),
                        .key_text = try allocator.dupe(u8, key3),
                        .mid_text = try allocator.dupe(u8, "] code="),
                        .value_text = try allocator.dupe(u8, val3),
                        .tail_text = try allocator.dupe(u8, "\n"),
                        .stratum = .near,
                    });
                    expected_answer = try std.fmt.allocPrint(allocator, "{s}, {s}, {s}", .{ val1, val2, val3 });
                    question_text = try std.fmt.allocPrint(allocator, "List the codes for {s}, {s}, and {s} separated by comma-space.", .{ key1, key2, key3 });
                } else {
                    expected_answer = try std.fmt.allocPrint(allocator, "{s}, {s}", .{ val1, val2 });
                    question_text = try std.fmt.allocPrint(allocator, "List the codes for {s} and {s} separated by comma-space.", .{ key1, key2 });
                }
            },
            .multi_hop_spread => {
                // 2-hop spread across far -> near (with decoy hop in mid)
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[ROUTE_HOP1 "),
                    .key_text = try allocator.dupe(u8, key1),
                    .mid_text = try allocator.dupe(u8, "] forwards_to="),
                    .value_text = try allocator.dupe(u8, key2),
                    .tail_text = try allocator.dupe(u8, " state=LIVE\n"),
                    .stratum = .far,
                });
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[ROUTE_HOP2 "),
                    .key_text = try allocator.dupe(u8, key2),
                    .mid_text = try allocator.dupe(u8, "] final_secret="),
                    .value_text = try allocator.dupe(u8, val2),
                    .tail_text = try allocator.dupe(u8, " state=LIVE\n"),
                    .stratum = .near,
                });
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[ROUTE_HOP1 {s}] forwards_to={s} state=REVOKED\n", .{ decoy_key1, decoy_key2 }));
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[ROUTE_HOP2 {s}] final_secret={s} state=REVOKED\n", .{ decoy_key2, dval2 }));
                expected_answer = try allocator.dupe(u8, val2);
                question_text = try std.fmt.allocPrint(allocator, "Follow the LIVE forwarding route starting at {s} and return its final_secret.", .{key1});
            },
            .adversarial_distractors => {
                // 1 active needle + 3 near-duplicate distractors placed BEFORE, BETWEEN, and AFTER!
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[LEDGER "),
                    .key_text = try allocator.dupe(u8, key1),
                    .mid_text = try allocator.dupe(u8, "] status=ACTIVE seal="),
                    .value_text = try allocator.dupe(u8, val1),
                    .tail_text = try allocator.dupe(u8, "\n"),
                    .stratum = primary_stratum,
                });
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[LEDGER {s}] status=SUPERSEDED seal={s}\n", .{ key1, dval1 }));
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[LEDGER {s}] status=ACTIVE seal={s}\n", .{ decoy_key1, dval2 }));
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[LEDGER {s}] status=REVOKED seal={s}\n", .{ decoy_key3, dval3 }));
                expected_answer = try allocator.dupe(u8, val1);
                question_text = try std.fmt.allocPrint(allocator, "Return the seal for exact LEDGER key {s} with status=ACTIVE (ignore SUPERSEDED/REVOKED or near-matching keys).", .{key1});
            },
            .paraphrase_semantic => {
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[MANIFEST] Vault compartment "),
                    .key_text = try allocator.dupe(u8, key1),
                    .mid_text = try allocator.dupe(u8, " holds the primary cryptographic credential "),
                    .value_text = try allocator.dupe(u8, val1),
                    .tail_text = try allocator.dupe(u8, " for overnight dispatch.\n"),
                    .stratum = primary_stratum,
                });
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[MANIFEST] Vault compartment {s} holds the deprecated backup credential {s} for archive.\n", .{ decoy_key1, dval1 }));
                expected_answer = try allocator.dupe(u8, val1);
                question_text = try std.fmt.allocPrint(allocator, "Which access passcode is assigned to storage bay {s} for night courier release?", .{key1});
            },
            .code_namespace => {
                var h1: [10]u8 = undefined;
                const hex_ns = generateHexTag(&h1, cfg.seed ^ 0x434f4445, ti);
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\npub const refract::vault::"),
                    .key_text = try std.fmt.allocPrint(allocator, "NS_{s}", .{hex_ns[2..]}),
                    .mid_text = try allocator.dupe(u8, "::PRIMARY_KEY: []const u8 = \""),
                    .value_text = try allocator.dupe(u8, val1),
                    .tail_text = try allocator.dupe(u8, "\";\n"),
                    .stratum = primary_stratum,
                });
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\npub const refract::vault::NS_{s}::FALLBACK_KEY: []const u8 = \"{s}\";\n", .{ hex_ns[2..], dval1 }));
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\npub const refract::staging::NS_{s}::PRIMARY_KEY: []const u8 = \"{s}\";\n", .{ hex_ns[2..], dval2 }));
                expected_answer = try allocator.dupe(u8, val1);
                question_text = try std.fmt.allocPrint(allocator, "What exact string literal is assigned to refract::vault::NS_{s}::PRIMARY_KEY?", .{hex_ns[2..]});
            },
            .aggregation_math => {
                const a: u64 = 120 + (splitMix64(cfg.seed ^ ti ^ 11) % 380);
                const b: u64 = 140 + (splitMix64(cfg.seed ^ ti ^ 22) % 410);
                const c: u64 = 30 + (splitMix64(cfg.seed ^ ti ^ 33) % 90);
                const ans = a + b - c;
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[TELEMETRY "),
                    .key_text = try allocator.dupe(u8, key1),
                    .mid_text = try allocator.dupe(u8, "] metric_alpha="),
                    .value_text = try std.fmt.allocPrint(allocator, "{d}", .{a}),
                    .tail_text = try allocator.dupe(u8, " units\n"),
                    .stratum = .far,
                });
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[TELEMETRY "),
                    .key_text = try allocator.dupe(u8, key1),
                    .mid_text = try allocator.dupe(u8, "] metric_beta="),
                    .value_text = try std.fmt.allocPrint(allocator, "{d}", .{b}),
                    .tail_text = try allocator.dupe(u8, " units\n"),
                    .stratum = .mid,
                });
                try facts.append(allocator, .{
                    .prefix_text = try allocator.dupe(u8, "\n[TELEMETRY "),
                    .key_text = try allocator.dupe(u8, key1),
                    .mid_text = try allocator.dupe(u8, "] metric_penalty="),
                    .value_text = try std.fmt.allocPrint(allocator, "{d}", .{c}),
                    .tail_text = try allocator.dupe(u8, " units\n"),
                    .stratum = .near,
                });
                try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[TELEMETRY {s}] metric_alpha={d} units\n", .{ decoy_key1, a + 77 }));
                expected_answer = try std.fmt.allocPrint(allocator, "{d}", .{ans});
                question_text = try std.fmt.allocPrint(allocator, "For TELEMETRY {s}, compute metric_alpha + metric_beta - metric_penalty as an exact integer.", .{key1});
            },
            .multilingual_utf8 => {
                // True UTF-8 diacritics & non-Latin scripts across 5 languages: DE, FR, ES, JA, ZH
                const lang_idx = (ti / NeedleCategory.ALL.len) % 5;
                switch (lang_idx) {
                    0 => { // German with true umlauts/eszett
                        try facts.append(allocator, .{
                            .prefix_text = try allocator.dupe(u8, "\n[PRÜFPROTOKOLL "),
                            .key_text = try allocator.dupe(u8, key1),
                            .mid_text = try allocator.dupe(u8, "] gültiger Zugriffsschlüssel="),
                            .value_text = try allocator.dupe(u8, val1),
                            .tail_text = try allocator.dupe(u8, " (bestätigt)\n"),
                            .stratum = primary_stratum,
                        });
                        try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[PRÜFPROTOKOLL {s}] ungültiger Schlüssel={s} (widerrufen)\n", .{ decoy_key1, dval1 }));
                        question_text = try std.fmt.allocPrint(allocator, "Wie lautet der gültige Zugriffsschlüssel für PRÜFPROTOKOLL {s}?", .{key1});
                    },
                    1 => { // French with true accents
                        try facts.append(allocator, .{
                            .prefix_text = try allocator.dupe(u8, "\n[REGISTRE "),
                            .key_text = try allocator.dupe(u8, key1),
                            .mid_text = try allocator.dupe(u8, "] clé d'accès vérifiée="),
                            .value_text = try allocator.dupe(u8, val1),
                            .tail_text = try allocator.dupe(u8, " (active)\n"),
                            .stratum = primary_stratum,
                        });
                        try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[REGISTRE {s}] clé révoquée={s}\n", .{ decoy_key1, dval1 }));
                        question_text = try std.fmt.allocPrint(allocator, "Quelle est la clé d'accès vérifiée pour REGISTRE {s}?", .{key1});
                    },
                    2 => { // Spanish with true tildes/accents
                        try facts.append(allocator, .{
                            .prefix_text = try allocator.dupe(u8, "\n[REGISTRO "),
                            .key_text = try allocator.dupe(u8, key1),
                            .mid_text = try allocator.dupe(u8, "] código de autorización="),
                            .value_text = try allocator.dupe(u8, val1),
                            .tail_text = try allocator.dupe(u8, " (vigente)\n"),
                            .stratum = primary_stratum,
                        });
                        try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n[REGISTRO {s}] código caducado={s}\n", .{ decoy_key1, dval1 }));
                        question_text = try std.fmt.allocPrint(allocator, "¿Cuál es el código de autorización vigente para REGISTRO {s}?", .{key1});
                    },
                    3 => { // Japanese UTF-8
                        try facts.append(allocator, .{
                            .prefix_text = try allocator.dupe(u8, "\n【記録 "),
                            .key_text = try allocator.dupe(u8, key1),
                            .mid_text = try allocator.dupe(u8, "】有効な認証コード="),
                            .value_text = try allocator.dupe(u8, val1),
                            .tail_text = try allocator.dupe(u8, "\n"),
                            .stratum = primary_stratum,
                        });
                        try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n【記録 {s}】失効した認証コード={s}\n", .{ decoy_key1, dval1 }));
                        question_text = try std.fmt.allocPrint(allocator, "記録 {s} の有効な認証コードは何ですか？", .{key1});
                    },
                    else => { // Chinese UTF-8
                        try facts.append(allocator, .{
                            .prefix_text = try allocator.dupe(u8, "\n【档案 "),
                            .key_text = try allocator.dupe(u8, key1),
                            .mid_text = try allocator.dupe(u8, "】有效授权密钥="),
                            .value_text = try allocator.dupe(u8, val1),
                            .tail_text = try allocator.dupe(u8, "\n"),
                            .stratum = primary_stratum,
                        });
                        try dist_texts.append(allocator, try std.fmt.allocPrint(allocator, "\n【档案 {s}】已撤销密钥={s}\n", .{ decoy_key1, dval1 }));
                        question_text = try std.fmt.allocPrint(allocator, "档案 {s} 的有效授权密钥是什么？", .{key1});
                    },
                }
                expected_answer = try allocator.dupe(u8, val1);
            },
        }
        errdefer allocator.free(expected_answer);
        defer allocator.free(question_text);

        const query_full = try formatQueryByStyle(allocator, qstyle, question_text);
        defer allocator.free(query_full);
        const query_toks = try encoder.encodeNoSpecial(allocator, query_full);
        defer allocator.free(query_toks);

        // Pre-encode each fact into exact `[prefix | key | mid | value | tail]` token segments
        // so we know exact key_span & value_span AND can force B=16 straddling alignment!
        const EncFact = struct {
            pref: []u32,
            key: []u32,
            mid: []u32,
            val: []u32,
            tail: []u32,
            stratum: DistanceStratum,

            fn totalLen(self: @This()) usize {
                return self.pref.len + self.key.len + self.mid.len + self.val.len + self.tail.len;
            }
            fn valOffsetWithin(self: @This()) usize {
                return self.pref.len + self.key.len + self.mid.len;
            }
            fn deinit(self: *@This(), a: std.mem.Allocator) void {
                a.free(self.pref);
                a.free(self.key);
                a.free(self.mid);
                a.free(self.val);
                a.free(self.tail);
            }
        };

        const enc_facts = try allocator.alloc(EncFact, facts.items.len);
        var ef_init: usize = 0;
        defer {
            for (enc_facts[0..ef_init]) |*ef| ef.deinit(allocator);
            allocator.free(enc_facts);
        }
        for (facts.items, 0..) |f, fi| {
            enc_facts[fi] = .{
                .pref = try encoder.encodeNoSpecial(allocator, f.prefix_text),
                .key = try encoder.encodeNoSpecial(allocator, f.key_text),
                .mid = try encoder.encodeNoSpecial(allocator, f.mid_text),
                .val = try encoder.encodeNoSpecial(allocator, f.value_text),
                .tail = try encoder.encodeNoSpecial(allocator, f.tail_text),
                .stratum = f.stratum,
            };
            ef_init += 1;
        }

        const enc_dists = try allocator.alloc([]u32, dist_texts.items.len);
        var ed_init: usize = 0;
        defer {
            for (enc_dists[0..ed_init]) |ed| allocator.free(ed);
            allocator.free(enc_dists);
        }
        for (dist_texts.items, 0..) |dt, di| {
            enc_dists[di] = try encoder.encodeNoSpecial(allocator, dt);
            ed_init += 1;
        }

        // Safe historical placement region: strictly `[safe_start, safe_end_excl)`
        // guaranteeing `start_tok >= pinned_sink_blocks * B` AND `end_tok < min(prompt_len - W, elig_blocks * B)`.
        const safe_start = @max(chat_prefix_toks.len + cfg.block_size, min_valid_tok);
        const tail_budget = query_toks.len + chat_suffix_toks.len;
        if (cfg.prompt_len <= safe_start + tail_budget + cfg.swa_window + 4 * cfg.block_size) {
            return error.ContextTooSmallForPlacement;
        }
        const safe_end_excl = @min(max_valid_tok, cfg.prompt_len - tail_budget - cfg.swa_window - cfg.block_size);
        if (safe_end_excl <= safe_start + 9 * cfg.block_size) {
            return error.ContextTooSmallForPlacement;
        }
        const region_len = safe_end_excl - safe_start;
        const band_w = region_len / 3;

        // Compute target insertion positions for each fact (spread across strata, phase-aligned for straddling!)
        var prompt: std.ArrayList(u32) = .empty;
        errdefer prompt.deinit(allocator);
        try prompt.ensureTotalCapacity(allocator, cfg.prompt_len);
        try prompt.appendSlice(allocator, chat_prefix_toks);

        // Deterministic starting offset inside the canonical haystack doc (shared across queries_per_prefix!).
        var doc_cursor: usize = @intCast(splitMix64(cfg.seed ^ prefix_group_idx) % doc.tokens.len);

        const needle_records = try allocator.alloc(NeedleRecord, enc_facts.len);
        errdefer allocator.free(needle_records);
        var distractor_records: std.ArrayList(DistractorRecord) = .empty;
        errdefer distractor_records.deinit(allocator);

        // Optional BEFORE-first distractor when we have >=1 distractors (adversarial ordering!)
        var dist_idx_used: usize = 0;
        if (enc_dists.len > 0) {
            const first_stratum = enc_facts[0].stratum;
            const first_band_start = safe_start + first_stratum.idx() * band_w;
            if (first_band_start > prompt.items.len + enc_dists[0].len + 2 * cfg.block_size) {
                const pre_pos = @max(safe_start, first_band_start - enc_dists[0].len - 2 * cfg.block_size);
                if (pre_pos > prompt.items.len) {
                    try appendDocSliceCycled(allocator, &prompt, doc.tokens, &doc_cursor, pre_pos - prompt.items.len);
                }
                const d_start = prompt.items.len;
                try prompt.appendSlice(allocator, enc_dists[0]);
                try distractor_records.append(allocator, .{
                    .span = .{ .start_tok = d_start, .end_tok = prompt.items.len },
                    .relative_pos = .before_first,
                });
                dist_idx_used += 1;
            }
        }

        for (enc_facts, 0..) |ef, fi| {
            const f_len = ef.totalLen();
            const b_start = safe_start + ef.stratum.idx() * band_w;
            const b_end = if (ef.stratum == .near) safe_end_excl else safe_start + (ef.stratum.idx() + 1) * band_w;
            const avail = b_end -| (b_start + f_len + cfg.block_size);
            const jitter: usize = if (avail > cfg.block_size) @intCast(splitMix64(cfg.seed ^ ti ^ (fi * 31)) % (avail - cfg.block_size)) else 0;
            var target_start = @max(prompt.items.len + cfg.block_size, b_start + jitter);

            // Enforce explicit B=16 straddling vs intra-block alignment on `value_span`!
            const val_off = ef.valOffsetWithin();
            const val_len = ef.val.len;
            const desired_val_mod: usize = switch (straddle_target) {
                .straddle_boundary => cfg.block_size - 1,
                .intra_block => if (val_len < cfg.block_size) 1 else 0,
            };
            const cur_val_mod = (target_start + val_off) % cfg.block_size;
            const align_delta = (desired_val_mod + cfg.block_size - cur_val_mod) % cfg.block_size;
            if (target_start + align_delta + f_len < safe_end_excl) {
                target_start += align_delta;
            }
            if (target_start + f_len >= safe_end_excl) {
                target_start = safe_end_excl - f_len - 1;
            }
            if (target_start > prompt.items.len) {
                try appendDocSliceCycled(allocator, &prompt, doc.tokens, &doc_cursor, target_start - prompt.items.len);
            }

            const full_start = prompt.items.len;
            try prompt.appendSlice(allocator, ef.pref);
            const key_start = prompt.items.len;
            try prompt.appendSlice(allocator, ef.key);
            const key_end = prompt.items.len;
            try prompt.appendSlice(allocator, ef.mid);
            const val_start = prompt.items.len;
            try prompt.appendSlice(allocator, ef.val);
            const val_end = prompt.items.len;
            try prompt.appendSlice(allocator, ef.tail);
            const full_end = prompt.items.len;

            const vspan = TokenSpan{ .start_tok = val_start, .end_tok = val_end };
            needle_records[fi] = .{
                .full_span = .{ .start_tok = full_start, .end_tok = full_end },
                .key_span = .{ .start_tok = key_start, .end_tok = key_end },
                .value_span = vspan,
                .stratum = ef.stratum,
                .value_straddles_block = vspan.straddlesBlock(cfg.block_size),
            };

            // Place a BETWEEN-needles distractor if available and more needles follow.
            if (dist_idx_used < enc_dists.len and fi + 1 < enc_facts.len) {
                const d_toks = enc_dists[dist_idx_used];
                if (prompt.items.len + 2 * cfg.block_size + d_toks.len < safe_end_excl) {
                    try appendDocSliceCycled(allocator, &prompt, doc.tokens, &doc_cursor, 2 * cfg.block_size);
                    const ds = prompt.items.len;
                    try prompt.appendSlice(allocator, d_toks);
                    try distractor_records.append(allocator, .{
                        .span = .{ .start_tok = ds, .end_tok = prompt.items.len },
                        .relative_pos = .between_needles,
                    });
                    dist_idx_used += 1;
                }
            }
        }

        // Place remaining distractors AFTER last needle (including close to query boundary, still outside W!)
        while (dist_idx_used < enc_dists.len) : (dist_idx_used += 1) {
            const d_toks = enc_dists[dist_idx_used];
            if (prompt.items.len + cfg.block_size + d_toks.len < safe_end_excl) {
                const gap = @min(3 * cfg.block_size, (safe_end_excl - prompt.items.len - d_toks.len) / 2);
                try appendDocSliceCycled(allocator, &prompt, doc.tokens, &doc_cursor, @max(cfg.block_size, gap));
                const ds = prompt.items.len;
                try prompt.appendSlice(allocator, d_toks);
                try distractor_records.append(allocator, .{
                    .span = .{ .start_tok = ds, .end_tok = prompt.items.len },
                    .relative_pos = .after_last,
                });
            }
        }

        // Fill remainder up to `cfg.prompt_len - tail_budget` with coherent haystack tokens from the same doc.
        const body_target = cfg.prompt_len - tail_budget;
        if (prompt.items.len > body_target) return error.ContextTooSmallForPlacement;
        try appendDocSliceCycled(allocator, &prompt, doc.tokens, &doc_cursor, body_target - prompt.items.len);
        try prompt.appendSlice(allocator, query_toks);
        try prompt.appendSlice(allocator, chat_suffix_toks);
        std.debug.assert(prompt.items.len == cfg.prompt_len);

        // Strictly verify sink/local/G_t invariants & extract required/key/value blocks!
        const blk_info = try validateAndExtractRequiredBlocks(
            allocator,
            needle_records,
            prompt.items.len,
            cfg.block_size,
            cfg.swa_window,
            cfg.pinned_sink_blocks,
        );

        var p_hasher = std.crypto.hash.sha2.Sha256.init(.{});
        for (prompt.items) |tk| {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, tk, .little);
            p_hasher.update(&b);
        }
        var p_dig: [32]u8 = undefined;
        p_hasher.final(&p_dig);
        const p_hex = phase4_corpus.digestToHex(p_dig);
        suite_hasher.update(&p_hex);
        suite_hasher.update(expected_answer);

        if (blk_info.any_value_straddles) {
            straddle_cnt += 1;
        } else {
            non_straddle_cnt += 1;
        }

        const grp_copy = try allocator.dupe(u8, doc.source_group_id);
        errdefer allocator.free(grp_copy);
        try uniq_groups.put(grp_copy, {});

        trials[ti] = .{
            .trial_id = ti,
            .category = cat,
            .primary_stratum = primary_stratum,
            .query_style = qstyle,
            .straddle_target = straddle_target,
            .source_group_id = grp_copy,
            .haystack_domain = doc.domain,
            .prefix_group_idx = prefix_group_idx,
            .query_variant_idx = query_variant_idx,
            .prompt_tokens = try prompt.toOwnedSlice(allocator),
            .prompt_sha256 = p_hex,
            .expected_answer = expected_answer,
            .needles = needle_records,
            .distractors = try distractor_records.toOwnedSlice(allocator),
            .required_blocks = blk_info.required_blocks,
            .key_blocks = blk_info.key_blocks,
            .value_blocks = blk_info.value_blocks,
            .eligible_blocks_at_end = blk_info.elig_blocks,
            .pinned_sink_blocks = cfg.pinned_sink_blocks,
            .swa_window = cfg.swa_window,
            .block_size = cfg.block_size,
            .any_value_straddles = blk_info.any_value_straddles,
        };
        t_init += 1;
    }

    var s_dig: [32]u8 = undefined;
    suite_hasher.final(&s_dig);

    return .{
        .trials = trials,
        .suite_sha256 = phase4_corpus.digestToHex(s_dig),
        .straddling_trial_count = straddle_cnt,
        .non_straddling_trial_count = non_straddle_cnt,
        .unique_source_groups = uniq_groups.count(),
    };
}

// ============================================================================
// 3. Recall Scoring (Prefill-End + Decode-Step-Union + Key/Value Breakdown)
// ============================================================================

pub const RecallBreakdown = struct {
    rec_blk: f64 = 0.0,
    all_req: bool = false,
    key_rec_blk: f64 = 0.0,
    val_rec_blk: f64 = 0.0,
    val_all_req: bool = false,
};

fn computeSetRecall(required: []const u32, selected: []const u32) struct { frac: f64, all: bool } {
    if (required.len == 0) return .{ .frac = 1.0, .all = true };
    var hit: usize = 0;
    for (required) |rb| {
        for (selected) |sb| {
            if (sb == rb) {
                hit += 1;
                break;
            }
        }
    }
    return .{
        .frac = @as(f64, @floatFromInt(hit)) / @as(f64, @floatFromInt(required.len)),
        .all = (hit == required.len),
    };
}

pub fn scoreRecallBreakdown(trial: *const HardNeedleTrial, selected_blocks: []const u32) RecallBreakdown {
    const r_all = computeSetRecall(trial.required_blocks, selected_blocks);
    const r_key = computeSetRecall(trial.key_blocks, selected_blocks);
    const r_val = computeSetRecall(trial.value_blocks, selected_blocks);
    return .{
        .rec_blk = r_all.frac,
        .all_req = r_all.all,
        .key_rec_blk = r_key.frac,
        .val_rec_blk = r_val.frac,
        .val_all_req = r_val.all,
    };
}

/// Exact normalized needle answer scorer (tolerates surrounding quotes/whitespace/backticks,
/// strictly rejects multi-answer hedging or partial substring leaks).
pub fn scoreNeedleAnswer(expected: []const u8, predicted: []const u8) bool {
    const raw_line = blk: {
        const trimmed = std.mem.trim(u8, predicted, " \t\r\n");
        if (std.mem.indexOfScalar(u8, trimmed, '\n')) |nl| {
            break :blk std.mem.trim(u8, trimmed[0..nl], " \t\r`\"'*");
        }
        break :blk std.mem.trim(u8, trimmed, " \t\r`\"'*");
    };
    const stripped = if (std.mem.endsWith(u8, raw_line, ".")) raw_line[0 .. raw_line.len - 1] else raw_line;
    const exp_trim = std.mem.trim(u8, expected, " \t\r\n");
    return std.ascii.eqlIgnoreCase(stripped, exp_trim);
}

// ============================================================================
// 4. Candidate Telemetry & Built-In K=0 Negative Control Runner
// ============================================================================

pub const CandidateNeedleOutcome = struct {
    trial_id: usize,
    correct: bool,
    prefill_recall: RecallBreakdown,
    decode_union_recall: RecallBreakdown,
    decode_min_step_rec_blk: f64,
    decode_steps_measured: usize,
    /// Realized per-layer resident recall at earliest answer-prediction step (step 0):
    /// union across all full-attention layers vs final full-attention layer only.
    timely_all_layers_recall: RecallBreakdown = .{},
    timely_final_layer_recall: RecallBreakdown = .{},
    /// Realized per-layer union at prefill end, across all decode steps, and per-step min.
    prefill_all_layers_recall: RecallBreakdown = .{},
    decode_union_all_layers_recall: RecallBreakdown = .{},
    decode_min_step_all_layers_rec_blk: f64 = 0.0,
    ckv_hits: u64,
    ckv_misses: u64,
    ckv_evictions: u64,
    p6_eligible_blocks_sum: u64 = 0,
    p6_shortlist_total: u64 = 0,
    p6_shortlist_resident: u64 = 0,
    p6_selected_total: u64 = 0,
    p6_selected_resident: u64 = 0,
    p6_selected_evicted: u64 = 0,
    p6_delivered_exact_blocks: u64 = 0,
    p6_delivered_bg_nodes: u64 = 0,
    p6_bg_overflow_drops: u64 = 0,
    lower_enc_decode_dispatches: u64,
    prefill_ms: f64,
    decode_ms: f64,
    emitted_tokens: usize,
};

pub const PairedDiscordance = struct {
    n11: usize = 0, // Native right, Candidate right
    n10: usize = 0, // Native right, Candidate wrong
    n01: usize = 0, // Native wrong, Candidate right
    n00: usize = 0, // Native wrong, Candidate wrong
};

pub const SuiteEvalSummary = struct {
    num_trials: usize,
    candidate_correct: usize,
    prefill_rec_blk_mean: f64,
    prefill_all_req_rate: f64,
    prefill_key_rec_mean: f64,
    prefill_val_rec_mean: f64,
    decode_union_rec_blk_mean: f64,
    decode_union_all_req_rate: f64,
    decode_union_key_rec_mean: f64,
    decode_union_val_rec_mean: f64,
    decode_min_step_rec_mean: f64,
    timely_all_layers_rec_blk_mean: f64 = 0.0,
    timely_all_layers_all_req_rate: f64 = 0.0,
    timely_final_layer_rec_blk_mean: f64 = 0.0,
    timely_final_layer_all_req_rate: f64 = 0.0,
    prefill_all_layers_rec_blk_mean: f64 = 0.0,
    decode_union_all_layers_rec_blk_mean: f64 = 0.0,
    decode_min_step_all_layers_rec_mean: f64 = 0.0,
    straddle_correct: usize,
    straddle_total: usize,
    non_straddle_correct: usize,
    non_straddle_total: usize,
    per_category_correct: [NeedleCategory.ALL.len]usize,
    per_category_total: [NeedleCategory.ALL.len]usize,
    per_stratum_correct: [DistanceStratum.ALL.len]usize,
    per_stratum_total: [DistanceStratum.ALL.len]usize,
    paired: PairedDiscordance,
};

pub fn summarizeNeedleOutcomes(
    trials: []const HardNeedleTrial,
    outcomes: []const CandidateNeedleOutcome,
    native_correct_opt: ?[]const bool,
) SuiteEvalSummary {
    var sum: SuiteEvalSummary = .{
        .num_trials = trials.len,
        .candidate_correct = 0,
        .prefill_rec_blk_mean = 0,
        .prefill_all_req_rate = 0,
        .prefill_key_rec_mean = 0,
        .prefill_val_rec_mean = 0,
        .decode_union_rec_blk_mean = 0,
        .decode_union_all_req_rate = 0,
        .decode_union_key_rec_mean = 0,
        .decode_union_val_rec_mean = 0,
        .decode_min_step_rec_mean = 0,
        .straddle_correct = 0,
        .straddle_total = 0,
        .non_straddle_correct = 0,
        .non_straddle_total = 0,
        .per_category_correct = @splat(0),
        .per_category_total = @splat(0),
        .per_stratum_correct = @splat(0),
        .per_stratum_total = @splat(0),
        .paired = .{},
    };
    if (trials.len == 0) return sum;

    var pf_rec: f64 = 0;
    var pf_all: usize = 0;
    var pf_key: f64 = 0;
    var pf_val: f64 = 0;
    var du_rec: f64 = 0;
    var du_all: usize = 0;
    var du_key: f64 = 0;
    var du_val: f64 = 0;
    var dm_rec: f64 = 0;
    var tl_all_rec: f64 = 0;
    var tl_all_req: usize = 0;
    var tl_fin_rec: f64 = 0;
    var tl_fin_req: usize = 0;
    var pf_al_rec: f64 = 0;
    var du_al_rec: f64 = 0;
    var dm_al_rec: f64 = 0;

    for (trials, 0..) |tr, i| {
        const oc = outcomes[i];
        const ci = tr.category.idx();
        const si = tr.primary_stratum.idx();
        sum.per_category_total[ci] += 1;
        sum.per_stratum_total[si] += 1;
        if (tr.any_value_straddles) {
            sum.straddle_total += 1;
            if (oc.correct) sum.straddle_correct += 1;
        } else {
            sum.non_straddle_total += 1;
            if (oc.correct) sum.non_straddle_correct += 1;
        }
        if (oc.correct) {
            sum.candidate_correct += 1;
            sum.per_category_correct[ci] += 1;
            sum.per_stratum_correct[si] += 1;
        }
        pf_rec += oc.prefill_recall.rec_blk;
        if (oc.prefill_recall.all_req) pf_all += 1;
        pf_key += oc.prefill_recall.key_rec_blk;
        pf_val += oc.prefill_recall.val_rec_blk;
        du_rec += oc.decode_union_recall.rec_blk;
        if (oc.decode_union_recall.all_req) du_all += 1;
        du_key += oc.decode_union_recall.key_rec_blk;
        du_val += oc.decode_union_recall.val_rec_blk;
        dm_rec += oc.decode_min_step_rec_blk;
        tl_all_rec += oc.timely_all_layers_recall.rec_blk;
        if (oc.timely_all_layers_recall.all_req) tl_all_req += 1;
        tl_fin_rec += oc.timely_final_layer_recall.rec_blk;
        if (oc.timely_final_layer_recall.all_req) tl_fin_req += 1;
        pf_al_rec += oc.prefill_all_layers_recall.rec_blk;
        du_al_rec += oc.decode_union_all_layers_recall.rec_blk;
        dm_al_rec += oc.decode_min_step_all_layers_rec_blk;

        if (native_correct_opt) |nat| {
            if (nat[i] and oc.correct) {
                sum.paired.n11 += 1;
            } else if (nat[i] and !oc.correct) {
                sum.paired.n10 += 1;
            } else if (!nat[i] and oc.correct) {
                sum.paired.n01 += 1;
            } else {
                sum.paired.n00 += 1;
            }
        }
    }

    const nf = @as(f64, @floatFromInt(trials.len));
    sum.prefill_rec_blk_mean = pf_rec / nf;
    sum.prefill_all_req_rate = @as(f64, @floatFromInt(pf_all)) / nf;
    sum.prefill_key_rec_mean = pf_key / nf;
    sum.prefill_val_rec_mean = pf_val / nf;
    sum.decode_union_rec_blk_mean = du_rec / nf;
    sum.decode_union_all_req_rate = @as(f64, @floatFromInt(du_all)) / nf;
    sum.decode_union_key_rec_mean = du_key / nf;
    sum.decode_union_val_rec_mean = du_val / nf;
    sum.decode_min_step_rec_mean = dm_rec / nf;
    sum.timely_all_layers_rec_blk_mean = tl_all_rec / nf;
    sum.timely_all_layers_all_req_rate = @as(f64, @floatFromInt(tl_all_req)) / nf;
    sum.timely_final_layer_rec_blk_mean = tl_fin_rec / nf;
    sum.timely_final_layer_all_req_rate = @as(f64, @floatFromInt(tl_fin_req)) / nf;
    sum.prefill_all_layers_rec_blk_mean = pf_al_rec / nf;
    sum.decode_union_all_layers_rec_blk_mean = du_al_rec / nf;
    sum.decode_min_step_all_layers_rec_mean = dm_al_rec / nf;
    return sum;
}

pub const NativeNeedleOutcome = struct {
    trial_id: usize,
    correct: bool,
    prefill_ms: f64,
    decode_ms: f64,
    emitted_tokens: usize,
};

pub fn summarizeNativeOutcomes(
    trials: []const HardNeedleTrial,
    outcomes: []const NativeNeedleOutcome,
) SuiteEvalSummary {
    var sum: SuiteEvalSummary = .{
        .num_trials = trials.len,
        .candidate_correct = 0,
        .prefill_rec_blk_mean = 1.0,
        .prefill_all_req_rate = 1.0,
        .prefill_key_rec_mean = 1.0,
        .prefill_val_rec_mean = 1.0,
        .decode_union_rec_blk_mean = 1.0,
        .decode_union_all_req_rate = 1.0,
        .decode_union_key_rec_mean = 1.0,
        .decode_union_val_rec_mean = 1.0,
        .decode_min_step_rec_mean = 1.0,
        .straddle_correct = 0,
        .straddle_total = 0,
        .non_straddle_correct = 0,
        .non_straddle_total = 0,
        .per_category_correct = @splat(0),
        .per_category_total = @splat(0),
        .per_stratum_correct = @splat(0),
        .per_stratum_total = @splat(0),
        .paired = .{},
    };
    if (trials.len == 0) return sum;
    for (trials, 0..) |tr, i| {
        const ok = outcomes[i].correct;
        const ci = tr.category.idx();
        const si = tr.primary_stratum.idx();
        sum.per_category_total[ci] += 1;
        sum.per_stratum_total[si] += 1;
        if (tr.any_value_straddles) {
            sum.straddle_total += 1;
            if (ok) sum.straddle_correct += 1;
        } else {
            sum.non_straddle_total += 1;
            if (ok) sum.non_straddle_correct += 1;
        }
        if (ok) {
            sum.candidate_correct += 1;
            sum.per_category_correct[ci] += 1;
            sum.per_stratum_correct[si] += 1;
        }
    }
    return sum;
}

/// Evaluates paired Native Qwen3.8 session over the exact same `HardNeedleSuite` trials.
pub fn evalNativeHardNeedles(
    allocator: std.mem.Allocator,
    nsess: *qwen38.Qwen38MetalSession,
    bpe: *const model.BpeTokenizer,
    trials: []const HardNeedleTrial,
    max_new_tokens: usize,
) ![]NativeNeedleOutcome {
    const eos_opt = bpe.eosId();
    const im_end_opt = findAddedTokenId(bpe, "<|im_end|>");

    const outcomes = try allocator.alloc(NativeNeedleOutcome, trials.len);
    errdefer allocator.free(outcomes);
    const gen_toks = try allocator.alloc(u32, max_new_tokens);
    defer allocator.free(gen_toks);

    for (trials, 0..) |*tr, i| {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

        nsess.reset();
        const t_p0 = nowNs();
        var lg = try nsess.prefill(tr.prompt_tokens);
        const pref_ms = elapsedMs(t_p0);

        const t_d0 = nowNs();
        var n_gen: usize = 0;
        for (0..max_new_tokens) |s| {
            const tok = try greedyArgmaxChecked(lg);
            if ((eos_opt != null and tok == eos_opt.?) or (im_end_opt != null and tok == im_end_opt.?)) break;
            gen_toks[s] = tok;
            n_gen = s + 1;
            if (s + 1 < max_new_tokens) {
                lg = try nsess.decodeStep(tok);
            }
        }
        const dec_ms = elapsedMs(t_d0);

        const decoded = try bpe.decode(allocator, gen_toks[0..n_gen]);
        defer allocator.free(decoded);
        const ok = scoreNeedleAnswer(tr.expected_answer, decoded);

        outcomes[i] = .{
            .trial_id = tr.trial_id,
            .correct = ok,
            .prefill_ms = pref_ms,
            .decode_ms = dec_ms,
            .emitted_tokens = n_gen,
        };
    }

    return outcomes;
}

pub const NeedleLedgerRecordMeta = struct {
    partition: []const u8,
    suite_sha256: []const u8,
    prompt_len: usize,
    cell: []const u8,
    is_native: bool,
    router_mode: []const u8,
    cache_policy: []const u8,
    kv_precision: []const u8,
    swa_window: u32,
    recall_k: u32,
    group_q: u32,
    subblock_count: u32,
    shortlist_alpha: u32,
    turn_trigger_enabled: bool = false,
    sticky_gamma: f32 = 0.85,
    sticky_beta: f32 = 0.0,
    xlayer_alpha: f32 = 0.0,
    prefill_route_q: u32 = 0,
    seed: u64 = 0,
    p7_sdpa_opt_stage: u8 = 0,
    p7_fast_prefill: bool = false,
    p6_bg_expand_budget: u32 = 0,
    p6_decode_router_refresh: u32 = 1,
    budget_infeasible: usize,
    mean_prefill_ms: f64,
    mean_decode_ms: f64,
};

/// Formats one metadata-only JSONL ledger record (hashes, metrics, counts, per-category/per-stratum,
/// paired stats, and binary `'0'`/`'1'` pass mask — ZERO raw text, prompts, or answers).
pub fn formatNeedleLedgerLineJson(
    allocator: std.mem.Allocator,
    meta: NeedleLedgerRecordMeta,
    sum: SuiteEvalSummary,
    pass_mask: []const bool,
    native_pass_mask_opt: ?[]const bool,
) ![]u8 {
    const cp = try phase6_stats.clopperPearson95Ci(sum.candidate_correct, sum.num_trials);

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    try buf.print(
        allocator,
        "{{\"record_type\":\"phase6_hard_needles\",\"generator_version\":\"{s}\",\"partition\":\"{s}\",\"suite_sha256\":\"{s}\",\"prompt_len\":{d},\"num_trials\":{d},\"cell\":\"{s}\",\"is_native\":{},\"router_mode\":\"{s}\",\"cache_policy\":\"{s}\",\"kv_precision\":\"{s}\",\"swa_window\":{d},\"recall_k\":{d},\"group_q\":{d},\"prefill_route_q\":{d},\"subblock_count\":{d},\"shortlist_alpha\":{d},\"turn_trigger_enabled\":{},\"sticky_gamma\":{d:.4},\"sticky_beta\":{d:.4},\"xlayer_alpha\":{d:.4}",
        .{
            PHASE6_NEEDLE_GENERATOR_VERSION,
            meta.partition,
            meta.suite_sha256,
            meta.prompt_len,
            sum.num_trials,
            meta.cell,
            meta.is_native,
            meta.router_mode,
            meta.cache_policy,
            meta.kv_precision,
            meta.swa_window,
            meta.recall_k,
            meta.group_q,
            meta.prefill_route_q,
            meta.subblock_count,
            meta.shortlist_alpha,
            meta.turn_trigger_enabled,
            meta.sticky_gamma,
            meta.sticky_beta,
            meta.xlayer_alpha,
        },
    );
    try buf.print(
        allocator,
        ",\"correct\":{d},\"accuracy\":{d:.6},\"cp95_lo\":{d:.6},\"cp95_hi\":{d:.6},\"prefill_rec\":{d:.6},\"prefill_all_req\":{d:.6},\"prefill_key_rec\":{d:.6},\"prefill_val_rec\":{d:.6},\"decode_union_rec\":{d:.6},\"decode_union_all_req\":{d:.6},\"decode_union_key_rec\":{d:.6},\"decode_union_val_rec\":{d:.6},\"decode_min_rec\":{d:.6},\"timely_all_layers_rec\":{d:.6},\"timely_all_layers_all_req\":{d:.6},\"timely_final_layer_rec\":{d:.6},\"timely_final_layer_all_req\":{d:.6},\"prefill_all_layers_rec\":{d:.6},\"decode_union_all_layers_rec\":{d:.6},\"decode_min_all_layers_rec\":{d:.6},\"straddle_correct\":{d},\"straddle_total\":{d},\"non_straddle_correct\":{d},\"non_straddle_total\":{d},\"budget_infeasible\":{d},\"mean_prefill_ms\":{d:.3},\"mean_decode_ms\":{d:.3}",
        .{
            sum.candidate_correct,
            cp.rate,
            cp.ci_lo,
            cp.ci_hi,
            sum.prefill_rec_blk_mean,
            sum.prefill_all_req_rate,
            sum.prefill_key_rec_mean,
            sum.prefill_val_rec_mean,
            sum.decode_union_rec_blk_mean,
            sum.decode_union_all_req_rate,
            sum.decode_union_key_rec_mean,
            sum.decode_union_val_rec_mean,
            sum.decode_min_step_rec_mean,
            sum.timely_all_layers_rec_blk_mean,
            sum.timely_all_layers_all_req_rate,
            sum.timely_final_layer_rec_blk_mean,
            sum.timely_final_layer_all_req_rate,
            sum.prefill_all_layers_rec_blk_mean,
            sum.decode_union_all_layers_rec_blk_mean,
            sum.decode_min_step_all_layers_rec_mean,
            sum.straddle_correct,
            sum.straddle_total,
            sum.non_straddle_correct,
            sum.non_straddle_total,
            meta.budget_infeasible,
            meta.mean_prefill_ms,
            meta.mean_decode_ms,
        },
    );
    try buf.print(
        allocator,
        ",\"seed\":{d},\"p7_sdpa_opt_stage\":{d},\"p7_fast_prefill\":{},\"p6_bg_expand_budget\":{d},\"p6_decode_router_refresh\":{d}",
        .{ meta.seed, meta.p7_sdpa_opt_stage, meta.p7_fast_prefill, meta.p6_bg_expand_budget, meta.p6_decode_router_refresh },
    );

    try buf.appendSlice(allocator, ",\"per_stratum\":{");
    for (DistanceStratum.ALL, 0..) |st, si| {
        if (si > 0) try buf.append(allocator, ',');
        try buf.print(allocator, "\"{s}\":{{\"correct\":{d},\"total\":{d}}}", .{
            @tagName(st),
            sum.per_stratum_correct[si],
            sum.per_stratum_total[si],
        });
    }
    try buf.appendSlice(allocator, "},\"per_category\":{");
    for (NeedleCategory.ALL, 0..) |cat, ci| {
        if (ci > 0) try buf.append(allocator, ',');
        try buf.print(allocator, "\"{s}\":{{\"correct\":{d},\"total\":{d}}}", .{
            @tagName(cat),
            sum.per_category_correct[ci],
            sum.per_category_total[ci],
        });
    }
    try buf.appendSlice(allocator, "},\"pass_mask\":\"");
    for (pass_mask) |ok| try buf.append(allocator, if (ok) '1' else '0');
    try buf.append(allocator, '"');

    if (native_pass_mask_opt) |nat_mask| {
        const mc = phase6_stats.exactMcNemarTest(sum.paired.n01, sum.paired.n10);
        const nc = try phase6_stats.newcombePairedDiff95Ci(sum.paired.n11, sum.paired.n01, sum.paired.n10, sum.paired.n00);
        try buf.print(
            allocator,
            ",\"paired\":{{\"n11\":{d},\"n10\":{d},\"n01\":{d},\"n00\":{d},\"diff_pp\":{d:.4},\"nc95_lo_pp\":{d:.4},\"nc95_hi_pp\":{d:.4},\"nc_one_sided_95_lo_pp\":{d:.4},\"mcnemar_p_two_sided\":{d:.6}}}",
            .{
                sum.paired.n11,
                sum.paired.n10,
                sum.paired.n01,
                sum.paired.n00,
                nc.diff_pp,
                nc.ci95_lo_pp,
                nc.ci95_hi_pp,
                nc.one_sided_95_lo_pp,
                mc.p_value_two_sided,
            },
        );
        try buf.appendSlice(allocator, ",\"native_pass_mask\":\"");
        for (nat_mask) |ok| try buf.append(allocator, if (ok) '1' else '0');
        try buf.append(allocator, '"');
    }

    try buf.append(allocator, '}');
    return try buf.toOwnedSlice(allocator);
}

fn greedyArgmaxChecked(logits: []const f32) NeedleError!u32 {
    var best_idx: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > best_val) {
            best_val = v;
            best_idx = @intCast(i);
        }
    }
    return best_idx;
}

fn findAddedTokenId(bpe: *const model.BpeTokenizer, content: []const u8) ?u32 {
    for (bpe.added_tokens) |at| {
        if (std.mem.eql(u8, at.content, content)) return at.id;
    }
    return null;
}

/// Evaluates candidate PHOTON session over a `HardNeedleSuite`, sampling `activeRecallBlocks()`
/// BOTH at prefill end AND on every decode step (union + min-step + key/value recall).
/// Set `override_k_zero = true` to run the built-in `K=0` summary-only negative control!
pub fn evalCandidateHardNeedles(
    allocator: std.mem.Allocator,
    sess: *MetalSession,
    bpe: *const model.BpeTokenizer,
    trials: []const HardNeedleTrial,
    max_new_tokens: usize,
    override_k_zero: bool,
    max_k0_leak_rate: f64,
) ![]CandidateNeedleOutcome {
    const eos_opt = bpe.eosId();
    const im_end_opt = findAddedTokenId(bpe, "<|im_end|>");

    const saved_eff_k = sess.effective_sparse_recall_k;
    const saved_ov_k = sess.config.sparse_recall_top_k_override;
    if (override_k_zero) {
        sess.effective_sparse_recall_k = 0;
        sess.config.sparse_recall_top_k_override = 0;
    }
    defer {
        sess.effective_sparse_recall_k = saved_eff_k;
        sess.config.sparse_recall_top_k_override = saved_ov_k;
    }

    const outcomes = try allocator.alloc(CandidateNeedleOutcome, trials.len);
    errdefer allocator.free(outcomes);
    const gen_toks = try allocator.alloc(u32, max_new_tokens);
    defer allocator.free(gen_toks);

    var union_blocks = std.AutoHashMap(u32, void).init(allocator);
    defer union_blocks.deinit();
    var union_slice: std.ArrayList(u32) = .empty;
    defer union_slice.deinit(allocator);
    var layer_step_blocks = std.AutoHashMap(u32, void).init(allocator);
    defer layer_step_blocks.deinit();
    var layer_step_slice: std.ArrayList(u32) = .empty;
    defer layer_step_slice.deinit(allocator);
    var layer_union_blocks = std.AutoHashMap(u32, void).init(allocator);
    defer layer_union_blocks.deinit();
    var layer_union_slice: std.ArrayList(u32) = .empty;
    defer layer_union_slice.deinit(allocator);

    try sess.setLayerTraceRecording(true);
    defer sess.setLayerTraceRecording(false) catch {};

    const collectAllLayersBlocks = struct {
        fn run(
            s_ptr: *const MetalSession,
            set_map: *std.AutoHashMap(u32, void),
            out_list: *std.ArrayList(u32),
            alloc: std.mem.Allocator,
            check_k0: bool,
        ) ![]const u32 {
            set_map.clearRetainingCapacity();
            out_list.clearRetainingCapacity();
            const n_layers = s_ptr.numFullAttnLayers();
            if (n_layers > 0) {
                for (0..n_layers) |li| {
                    const lb = s_ptr.activeRecallBlocksForLayer(li);
                    if (check_k0 and lb.len > 0) return error.NegativeControlRecallActive;
                    for (lb) |b| try set_map.put(b, {});
                }
            } else {
                const fb = s_ptr.activeRecallBlocks();
                if (check_k0 and fb.len > 0) return error.NegativeControlRecallActive;
                for (fb) |b| try set_map.put(b, {});
            }
            var it = set_map.keyIterator();
            while (it.next()) |kp| try out_list.append(alloc, kp.*);
            return out_list.items;
        }
    }.run;

    var correct_cnt: usize = 0;

    for (trials, 0..) |*tr, i| {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

        sess.config.oracle_target_blocks = &.{};
        sess.config.fixed_recall_blocks = &.{};
        sess.gpu_stats.reset();
        const gs_trial_before = sess.gpu_stats;

        const t_p0 = nowNs();
        try sess.prefill(tr.prompt_tokens);
        const pref_ms = elapsedMs(t_p0);
        _ = sess.releaseLowerEncoders();

        // 1. Prefill-end active recall blocks (final layer + realized union across all full-attn layers)
        const n_full_layers = sess.numFullAttnLayers();
        const prefill_final_sel: []const u32 = if (n_full_layers > 0)
            sess.activeRecallBlocksForLayer(n_full_layers - 1)
        else
            sess.activeRecallBlocks();
        if (override_k_zero and prefill_final_sel.len > 0) return error.NegativeControlRecallActive;
        const pf_bd = scoreRecallBreakdown(tr, prefill_final_sel);

        const pf_all_layers_sel = try collectAllLayersBlocks(sess, &layer_step_blocks, &layer_step_slice, allocator, override_k_zero);
        const pf_all_bd = scoreRecallBreakdown(tr, pf_all_layers_sel);

        // Earliest answer-prediction timely consumption (step 0 logits are produced from prefill-end attention)
        const timely_all_bd = pf_all_bd;
        const timely_final_bd = pf_bd;

        union_blocks.clearRetainingCapacity();
        for (prefill_final_sel) |b| try union_blocks.put(b, {});
        layer_union_blocks.clearRetainingCapacity();
        for (pf_all_layers_sel) |b| try layer_union_blocks.put(b, {});

        const gs_post_pref = sess.gpu_stats;
        var min_step_rec: f64 = pf_bd.rec_blk;
        var min_step_all_layers_rec: f64 = pf_all_bd.rec_blk;
        var dec_steps: usize = 0;

        const t_d0 = nowNs();
        var n_gen: usize = 0;
        for (0..max_new_tokens) |s| {
            const lg = try sess.nextLogits();
            const tok = try greedyArgmaxChecked(lg);
            if ((eos_opt != null and tok == eos_opt.?) or (im_end_opt != null and tok == im_end_opt.?)) break;
            gen_toks[s] = tok;
            n_gen = s + 1;
            if (s + 1 < max_new_tokens) {
                _ = try sess.stepForcedToken(tok);
                // 2. Sample realized per-layer resident recall blocks on EVERY decode step
                const step_final_sel: []const u32 = if (n_full_layers > 0)
                    sess.activeRecallBlocksForLayer(n_full_layers - 1)
                else
                    sess.activeRecallBlocks();
                if (override_k_zero and step_final_sel.len > 0) return error.NegativeControlRecallActive;
                const step_all_sel = try collectAllLayersBlocks(sess, &layer_step_blocks, &layer_step_slice, allocator, override_k_zero);
                dec_steps += 1;
                for (step_final_sel) |b| try union_blocks.put(b, {});
                for (step_all_sel) |b| try layer_union_blocks.put(b, {});
                const step_bd = scoreRecallBreakdown(tr, step_final_sel);
                if (step_bd.rec_blk < min_step_rec) min_step_rec = step_bd.rec_blk;
                const step_all_bd = scoreRecallBreakdown(tr, step_all_sel);
                if (step_all_bd.rec_blk < min_step_all_layers_rec) min_step_all_layers_rec = step_all_bd.rec_blk;
            }
        }
        const dec_ms = elapsedMs(t_d0);

        const gs_dec = try metal.photon_runtime.MetalGpuStats.diffChecked(sess.gpu_stats, gs_post_pref);
        const low_dec = gs_dec.lower_encoder_decode_dispatches;
        if (low_dec > 0) return error.LowerEncoderDispatchedInDecode;
        const gs_trial = try metal.photon_runtime.MetalGpuStats.diffChecked(sess.gpu_stats, gs_trial_before);

        union_slice.clearRetainingCapacity();
        var uit = union_blocks.keyIterator();
        while (uit.next()) |kp| try union_slice.append(allocator, kp.*);
        const du_bd = scoreRecallBreakdown(tr, union_slice.items);

        layer_union_slice.clearRetainingCapacity();
        var luit = layer_union_blocks.keyIterator();
        while (luit.next()) |kp| try layer_union_slice.append(allocator, kp.*);
        const du_all_bd = scoreRecallBreakdown(tr, layer_union_slice.items);

        const decoded = try bpe.decode(allocator, gen_toks[0..n_gen]);
        defer allocator.free(decoded);
        const ok = scoreNeedleAnswer(tr.expected_answer, decoded);
        if (ok) correct_cnt += 1;

        outcomes[i] = .{
            .trial_id = tr.trial_id,
            .correct = ok,
            .prefill_recall = pf_bd,
            .decode_union_recall = du_bd,
            .decode_min_step_rec_blk = min_step_rec,
            .decode_steps_measured = dec_steps,
            .timely_all_layers_recall = timely_all_bd,
            .timely_final_layer_recall = timely_final_bd,
            .prefill_all_layers_recall = pf_all_bd,
            .decode_union_all_layers_recall = du_all_bd,
            .decode_min_step_all_layers_rec_blk = min_step_all_layers_rec,
            .ckv_hits = gs_trial.compressed_kv_hits,
            .ckv_misses = gs_trial.compressed_kv_misses,
            .ckv_evictions = gs_trial.compressed_kv_evictions,
            .p6_eligible_blocks_sum = gs_trial.p6_eligible_blocks_sum,
            .p6_shortlist_total = gs_trial.p6_shortlist_total,
            .p6_shortlist_resident = gs_trial.p6_shortlist_resident,
            .p6_selected_total = gs_trial.p6_selected_total,
            .p6_selected_resident = gs_trial.p6_selected_resident,
            .p6_selected_evicted = gs_trial.p6_selected_evicted,
            .p6_delivered_exact_blocks = gs_trial.p6_delivered_exact_blocks,
            .p6_delivered_bg_nodes = gs_trial.p6_delivered_bg_nodes,
            .p6_bg_overflow_drops = gs_trial.p6_bg_overflow_drops,
            .lower_enc_decode_dispatches = low_dec,
            .prefill_ms = pref_ms,
            .decode_ms = dec_ms,
            .emitted_tokens = n_gen,
        };
    }

    if (override_k_zero and trials.len > 0) {
        const leak_rate = @as(f64, @floatFromInt(correct_cnt)) / @as(f64, @floatFromInt(trials.len));
        if (leak_rate > max_k0_leak_rate) return error.NegativeControlLeakDetected;
    }

    return outcomes;
}
