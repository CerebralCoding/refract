const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const photon = @import("../photon/mod.zig");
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

const Device = metal.Device;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalPhotonWeights = metal.MetalPhotonWeights;
const MetalSession = metal.MetalSession;

pub const DEFAULT_PHASE5_LEDGER_PATH: []const u8 = "docs/experiments/wsp/phase5_ledger.jsonl";
pub const DEFAULT_DEV_TRIALS: usize = 24;
pub const MIN_CONFIRMATION_TRIALS: usize = 100;
pub const DEFAULT_NEEDLE_SEED: u64 = 2026_1216_0330;

pub const RetrievalError = error{
    Phase4LedgerProtected,
    DrafterMustBeDisabled,
    ConfirmationRequiresPromotionLock,
    ConfirmationMinTrialsNotMet,
    OracleModeForbiddenOnConfirmation,
    NeedleInsideLocalWindow,
    EmptyRequiredBlocks,
    ZeroTrials,
    ContextTooSmallForWindow,
    TrialPromptMismatch,
    TrialCountMismatch,
    LowerEncoderDispatchedInRecGen,
    NoModelConfigured,
    InvalidCategory,
    InvalidStratum,
    InvalidReprAblation,
    OracleLeakDetected,
    InvalidBlockSize,
    CheckpointWindowMismatch,
    CheckpointBlockSizeMismatch,
};

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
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

pub fn validatePhase5LedgerPath(path: []const u8) RetrievalError!void {
    if (std.mem.endsWith(u8, path, "phase4_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase3_ledger.jsonl") or
        std.mem.endsWith(u8, path, "phase2_ledger.jsonl"))
    {
        return error.Phase4LedgerProtected;
    }
}

// ============================================================================
// 1. Categories, Distance Strata & Controlled Representation Ablations (§5.3)
// ============================================================================

pub const NeedleCategory = enum(u8) {
    single_needle = 0,
    multi_needle = 1,
    multi_hop = 2,
    distractors = 3,
    paraphrase = 4,
    code_symbol = 5,
    math_premises = 6,
    multilingual = 7,

    pub const ALL = [_]NeedleCategory{
        .single_needle,
        .multi_needle,
        .multi_hop,
        .distractors,
        .paraphrase,
        .code_symbol,
        .math_premises,
        .multilingual,
    };

    pub fn idx(self: NeedleCategory) usize {
        return @intFromEnum(self);
    }

    pub fn name(self: NeedleCategory) []const u8 {
        return @tagName(self);
    }

    pub fn parse(s: []const u8) ?NeedleCategory {
        inline for (ALL) |c| {
            if (std.mem.eql(u8, s, @tagName(c))) return c;
        }
        return null;
    }
};

pub const DistanceStratum = enum(u8) {
    near = 0,
    mid = 1,
    far = 2,

    pub const ALL = [_]DistanceStratum{ .near, .mid, .far };

    pub fn idx(self: DistanceStratum) usize {
        return @intFromEnum(self);
    }

    pub fn name(self: DistanceStratum) []const u8 {
        return @tagName(self);
    }

    pub fn parse(s: []const u8) ?DistanceStratum {
        inline for (ALL) |d| {
            if (std.mem.eql(u8, s, @tagName(d))) return d;
        }
        return null;
    }
};

pub const ReprAblationKind = enum(u8) {
    int8_cached = 0,
    exact_kv = 1,
    summary_only = 2,
    stateless_halo = 3,

    pub fn name(self: ReprAblationKind) []const u8 {
        return @tagName(self);
    }

    pub fn parse(s: []const u8) ?ReprAblationKind {
        if (std.mem.eql(u8, s, "int8_cached") or std.mem.eql(u8, s, "int8")) return .int8_cached;
        if (std.mem.eql(u8, s, "exact_kv") or std.mem.eql(u8, s, "exact")) return .exact_kv;
        if (std.mem.eql(u8, s, "summary_only") or std.mem.eql(u8, s, "summary")) return .summary_only;
        if (std.mem.eql(u8, s, "stateless_halo") or std.mem.eql(u8, s, "stateless")) return .stateless_halo;
        return null;
    }

    pub fn isDiagnosticOracle(self: ReprAblationKind) bool {
        return self == .exact_kv;
    }

    pub fn toRecallReprMode(self: ReprAblationKind) generation.RecallRepresentationMode {
        return switch (self) {
            .int8_cached => .compressed_kv_int8,
            .exact_kv => .exact_kv_oracle,
            .summary_only => .stateless_halo,
            .stateless_halo => .stateless_halo,
        };
    }
};

pub const ReprAblationSuite = enum(u8) {
    single_op = 0,
    all_controlled = 1,
    exact_kv = 2,
    int8_cached = 3,
    summary_only = 4,

    pub fn parse(s: []const u8) ?ReprAblationSuite {
        if (std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "single") or std.mem.eql(u8, s, "single_op")) return .single_op;
        if (std.mem.eql(u8, s, "all") or std.mem.eql(u8, s, "all_controlled") or std.mem.eql(u8, s, "controlled")) return .all_controlled;
        if (std.mem.eql(u8, s, "exact_kv") or std.mem.eql(u8, s, "exact")) return .exact_kv;
        if (std.mem.eql(u8, s, "int8_cached") or std.mem.eql(u8, s, "int8")) return .int8_cached;
        if (std.mem.eql(u8, s, "summary_only") or std.mem.eql(u8, s, "summary")) return .summary_only;
        return null;
    }
};

// ============================================================================
// 2. Frozen Exact Normalized Answer Scorer (Zero Substring False Positives)
// ============================================================================

fn stripTrailingStopTokens(raw: []const u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    const stops = [_][]const u8{ "<|im_end|>", "<|endoftext|>", "</s>" };
    while (true) {
        var stripped = false;
        for (stops) |st| {
            if (std.mem.endsWith(u8, s, st)) {
                s = std.mem.trim(u8, s[0 .. s.len - st.len], " \t\r\n");
                stripped = true;
            }
        }
        if (!stripped) break;
    }
    return s;
}

/// Deterministic, frozen text normalization for exact needle answer scoring:
/// - Strips trailing special stop markers (`<|im_end|>`, `<|endoftext|>`).
/// - Lowercases ASCII letters (`A-Z` -> `a-z`) while preserving non-ASCII UTF-8 bytes verbatim.
/// - Preserves `-` immediately preceding an ASCII digit when not preceded by alphanumeric
///   (keeping negative numbers distinct from positive numbers) and `.` strictly between
///   two ASCII digits (preserving decimals like `3.14`).
/// - Collapses all other ASCII punctuation and whitespace into single spaces and trims ends.
pub fn normalizeAnswer(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const trimmed = stripTrailingStopTokens(raw);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var pending_space = false;
    for (trimmed, 0..) |ch, i| {
        if (ch >= 0x80) {
            if (pending_space and out.items.len > 0) try out.append(allocator, ' ');
            pending_space = false;
            try out.append(allocator, ch);
            continue;
        }
        const is_alnum = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9');
        if (is_alnum) {
            if (pending_space and out.items.len > 0) try out.append(allocator, ' ');
            pending_space = false;
            try out.append(allocator, if (ch >= 'A' and ch <= 'Z') ch + 32 else ch);
            continue;
        }
        if (ch == '-' and i + 1 < trimmed.len and (trimmed[i + 1] >= '0' and trimmed[i + 1] <= '9')) {
            const prev_alnum = if (i > 0)
                ((trimmed[i - 1] >= 'a' and trimmed[i - 1] <= 'z') or
                    (trimmed[i - 1] >= 'A' and trimmed[i - 1] <= 'Z') or
                    (trimmed[i - 1] >= '0' and trimmed[i - 1] <= '9'))
            else
                false;
            if (!prev_alnum) {
                if (pending_space and out.items.len > 0) try out.append(allocator, ' ');
                pending_space = false;
                try out.append(allocator, '-');
                continue;
            }
        }
        if (ch == '.' and i > 0 and i + 1 < trimmed.len and
            (trimmed[i - 1] >= '0' and trimmed[i - 1] <= '9') and
            (trimmed[i + 1] >= '0' and trimmed[i + 1] <= '9'))
        {
            pending_space = false;
            try out.append(allocator, '.');
            continue;
        }
        // Any other ASCII punctuation or whitespace acts as a token separator.
        if (out.items.len > 0) pending_space = true;
    }

    return out.toOwnedSlice(allocator);
}

/// Frozen exact normalized match scorer: compares full normalized strings with `std.mem.eql`.
/// NEVER performs substring matching, eliminating substring false positives such as
/// `"The answer is 42"`, `"420"`, `"142"`, or `"42 or 99"` matching `"42"`.
pub fn scoreExactNormalizedAnswer(
    allocator: std.mem.Allocator,
    predicted_raw: []const u8,
    expected_raw: []const u8,
) !bool {
    const norm_pred = try normalizeAnswer(allocator, predicted_raw);
    defer allocator.free(norm_pred);
    const norm_exp = try normalizeAnswer(allocator, expected_raw);
    defer allocator.free(norm_exp);
    if (norm_exp.len == 0) return false;
    return std.mem.eql(u8, norm_pred, norm_exp);
}

// ============================================================================
// 3. Deterministic Paired Needle Trial Generator (§5.3)
// ============================================================================

pub const NeedleSpan = struct {
    start_tok: usize,
    end_tok: usize,
};

pub const NeedleTrialSpec = struct {
    trial_id: []u8,
    /// Independent cluster key for `phase5_stats` bootstrap (haystack document/group ID or trial ID).
    group_id: []u8,
    category: NeedleCategory,
    stratum: DistanceStratum,
    prompt_tokens: []u32,
    prompt_sha256: [64]u8,
    expected_answer: []u8,
    needle_spans: []NeedleSpan,
    /// Sorted, deduplicated required block IDs `R` covering ALL blocks spanned by every required needle.
    required_blocks: []u32,
    eligible_blocks: usize,
    swa_window: usize,
    block_size: usize,
    max_needle_end_pos: usize,
    min_needle_distance: usize,
    phase_offset: usize,

    pub fn deinit(self: *NeedleTrialSpec, allocator: std.mem.Allocator) void {
        allocator.free(self.trial_id);
        allocator.free(self.group_id);
        allocator.free(self.prompt_tokens);
        allocator.free(self.expected_answer);
        allocator.free(self.needle_spans);
        allocator.free(self.required_blocks);
    }
};

pub const NeedleTrialSet = struct {
    allocator: std.mem.Allocator,
    partition: phase4_corpus.PartitionKind,
    seed: u64,
    target_prompt_tokens: usize,
    swa_window: usize,
    block_size: usize,
    trials: []NeedleTrialSpec,
    combined_prompt_sha256: [64]u8,
    haystack_source_sha256: [64]u8,

    pub fn deinit(self: *NeedleTrialSet) void {
        for (self.trials) |*t| t.deinit(self.allocator);
        self.allocator.free(self.trials);
        self.trials = &.{};
    }
};

pub const NeedleGenConfig = struct {
    n_trials: usize = DEFAULT_DEV_TRIALS,
    target_prompt_tokens: usize = 2048,
    swa_window: usize = 128,
    block_size: usize = 16,
    seed: u64 = DEFAULT_NEEDLE_SEED,
    partition: phase4_corpus.PartitionKind = .development,
    /// Optional local haystack document texts (dev or confirmation partition).
    /// When empty, uses partition-disjoint deterministic built-in haystack corpora.
    haystack_texts: []const []const u8 = &.{},
    /// Optional independent group IDs corresponding to `haystack_texts`.
    haystack_group_ids: []const []const u8 = &.{},
};

const DEV_HAYSTACK_PARAGRAPHS = [_][]const u8{
    "Northern coastal meteorological observatories record barometric gradients across winter squall lines while tide gauges log estuary swell intervals. ",
    "Regional forestry surveys monitor timber canopy regeneration along granite watershed slopes where spring snowmelt supplies shallow alpine basins. ",
    "Maritime pilotage bulletins revise anchorage schedules whenever offshore currents shift across the dredged channel beside the outer breakwater. ",
    "Stratigraphic field logs document marine limestone beds interlaced with thin volcanic tuff layers deposited along ancient continental shelves. ",
    "Municipal aqueduct crews inspect bronze pressure regulators before autumn maintenance windows close the northern distribution mains. ",
    "Observatory almanacs tabulate lunar libration curves alongside meridian transit timings for refraction corrections at mid-latitude domes. ",
    "Botanical conservatories balance daytime humidity using motorized roof louvers and slatted cedar screens throughout late summer afternoons. ",
    "Freight dispatch manuals specify lantern signaling cadence for switching yards operating through dense valley river mist at dawn. ",
    "Hydrographic vessels map shoal contours using multibeam sonar sweeps calibrated against salinity profiles measured from anchored buoys. ",
    "Archival bookbinders catalog rag-paper watermarks and iron-gall ink formulas recovered from nineteenth-century port customs ledgers. ",
};

const CONFIRM_HAYSTACK_PARAGRAPHS = [_][]const u8{
    "Alpine glaciology stations measure firn compaction rates inside deep ice cores extracted near wind-scoured saddles above the timberline. ",
    "Ceramic kiln technicians adjust flue damper apertures to maintain reducing atmospheres while firing stoneware vessels with feldspar glazes. ",
    "Substation relay engineers verify differential protection settings across high-voltage busbars before energizing refurbished step-down transformers. ",
    "Paleobotanical collections preserve compressed fern fronds embedded within fine siltstone plates quarried from Carboniferous delta basins. ",
    "Acoustic chamber tests chart reverberation decay times across perforated oak panels installed around symphony rehearsal balconies. ",
    "Cartographic drafting offices cross-check trigonometric leveling benchmarks surveyed between island lighthouses and mainland triangulation pillars. ",
    "Silviculture notes compare mycorrhizal root colonization in mixed beech groves growing over calcareous loam and sandy glacial till. ",
    "Canal lock operators inspect hydraulic wicket gates and masonry spillways following heavy spring runoff along the upper navigation reach. ",
    "Metallurgical foundries analyze grain boundary precipitates in tempered bronze alloys cast for marine propeller bearings. ",
    "Ornithological ringing stations log autumn migration stopover durations across brackish reed marshes bordering sheltered lagoons. ",
};

const ENTITY_TAGS = [_][]const u8{
    "AMBER-FOX",   "COBALT-OWL",   "CRIMSON-ELK", "EMERALD-JAY",
    "GRANITE-RAM", "INDIGO-YAK",   "JASPER-COD",  "MARBLE-BEE",
    "NICKEL-ANT",  "OCHRE-BAT",    "QUARTZ-EEL",  "SILVER-APE",
    "TOPAZ-HEN",   "UMBER-PUG",    "VIOLET-GNU",  "ZIRCON-KOI",
    "BASALT-FIN",  "CEDAR-WASP",   "FLINT-MOTH",  "IVORY-SEAL",
    "LAUREL-CRAB", "MAPLE-NEWT",   "OPAL-IBIS",   "SLATE-WREN",
};

const DISTRACTOR_TAGS = [_][]const u8{
    "AMBER-DOG",   "COBALT-HEN",   "CRIMSON-YAK", "EMERALD-COD",
    "GRANITE-FOX", "INDIGO-OWL",   "JASPER-ELK",  "MARBLE-JAY",
    "NICKEL-RAM",  "OCHRE-ANT",    "QUARTZ-BAT",  "SILVER-EEL",
};

const CODE_FUNCS = [_][]const u8{
    "computeShardChecksum", "resolveRouteBudget", "decodeBlockHeader", "packQuantScale",
    "verifyManifestHash",   "mergeClusterScores", "selectRecallWindow", "alignFrameStride",
};

/// Computes the exact deduplicated, sorted required-block set `R` covering EVERY block
/// spanned by EVERY needle in `spans`, and verifies that every needle ends strictly outside
/// the local SWA window (`span.end_tok < prompt_len - swa_window`) AND every required block
/// is strictly `< eligible_blocks`.
pub fn computeAndVerifyRequiredBlocks(
    allocator: std.mem.Allocator,
    spans: []const NeedleSpan,
    prompt_len: usize,
    swa_window: usize,
    block_size: usize,
) !struct { required_blocks: []u32, eligible_blocks: usize, max_needle_end_pos: usize } {
    if (block_size == 0) return error.InvalidBlockSize;
    if (spans.len == 0) return error.EmptyRequiredBlocks;
    if (prompt_len <= swa_window) return error.ContextTooSmallForWindow;

    const elig = photon.ops.eligibleRecallBlockCount((prompt_len - 1) / block_size, block_size, swa_window);
    if (elig == 0) return error.ContextTooSmallForWindow;

    var blocks: std.ArrayList(u32) = .empty;
    errdefer blocks.deinit(allocator);

    var max_end: usize = 0;
    for (spans) |sp| {
        if (sp.end_tok <= sp.start_tok) return error.EmptyRequiredBlocks;
        if (sp.end_tok >= prompt_len - swa_window) {
            return error.NeedleInsideLocalWindow;
        }
        if (sp.end_tok > max_end) max_end = sp.end_tok;

        const b0 = sp.start_tok / block_size;
        const b1 = (sp.end_tok - 1) / block_size;
        var b = b0;
        while (b <= b1) : (b += 1) {
            if (b >= elig) return error.NeedleInsideLocalWindow;
            const bu: u32 = @intCast(b);
            var seen = false;
            for (blocks.items) |ex| {
                if (ex == bu) {
                    seen = true;
                    break;
                }
            }
            if (!seen) try blocks.append(allocator, bu);
        }
    }

    if (blocks.items.len == 0) return error.EmptyRequiredBlocks;
    std.mem.sort(u32, blocks.items, {}, std.sort.asc(u32));

    return .{
        .required_blocks = try blocks.toOwnedSlice(allocator),
        .eligible_blocks = elig,
        .max_needle_end_pos = max_end,
    };
}

fn appendFillerTokens(
    allocator: std.mem.Allocator,
    dst: *std.ArrayList(u32),
    pool: []const []const u32,
    target_add: usize,
    cursor: *usize,
) !void {
    if (target_add == 0 or pool.len == 0) return;
    var added: usize = 0;
    while (added < target_add) {
        const chunk = pool[cursor.* % pool.len];
        cursor.* += 1;
        if (chunk.len == 0) continue;
        const take = @min(chunk.len, target_add - added);
        try dst.appendSlice(allocator, chunk[0..take]);
        added += take;
    }
}

/// Tokenizes a Qwen3.8 chat segment cleanly (preserving special tokens only on template spans).
fn encodeTemplateWrappedPrompt(
    allocator: std.mem.Allocator,
    bpe: *const model.BpeTokenizer,
    text: []const u8,
    origin: model.tokenizer.PromptOrigin,
) ![]u32 {
    const span = [_]model.tokenizer.PromptSpan{.{
        .start = 0,
        .len = text.len,
        .origin = origin,
    }};
    return bpe.encodeWithSpans(allocator, text, &span, .{ .add_bos = false, .add_eos = false });
}

/// Deterministically builds `cfg.n_trials` paired needle retrieval trials covering all 8
/// categories (`NeedleCategory.ALL`) and all 3 distance strata (`near`, `mid`, `far`),
/// strictly enforcing `needle_end_pos < prompt_len - W` and `block < eligible_blocks` for
/// every single required needle span.
pub fn buildNeedleTrialSet(
    allocator: std.mem.Allocator,
    bpe: *const model.BpeTokenizer,
    cfg: NeedleGenConfig,
) !NeedleTrialSet {
    if (cfg.n_trials == 0) return error.ZeroTrials;
    if (cfg.block_size == 0) return error.InvalidBlockSize;
    if (cfg.partition == .confirmation and cfg.n_trials < MIN_CONFIRMATION_TRIALS) {
        return error.ConfirmationMinTrialsNotMet;
    }

    const raw_haystack: []const []const u8 = if (cfg.haystack_texts.len > 0)
        cfg.haystack_texts
    else if (cfg.partition == .confirmation)
        &CONFIRM_HAYSTACK_PARAGRAPHS
    else
        &DEV_HAYSTACK_PARAGRAPHS;

    // Hash haystack provenance & pre-tokenize filler chunks once.
    var h_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var filler_pool = try allocator.alloc([]u32, raw_haystack.len);
    var pool_init: usize = 0;
    defer {
        for (filler_pool[0..pool_init]) |sl| allocator.free(sl);
        allocator.free(filler_pool);
    }
    for (raw_haystack, 0..) |txt, i| {
        h_hasher.update(txt);
        filler_pool[i] = try bpe.encodeNoSpecial(allocator, txt);
        pool_init += 1;
    }
    var h_dig: [32]u8 = undefined;
    h_hasher.final(&h_dig);
    const haystack_sha = phase4_corpus.digestToHex(h_dig);

    const pool_const = try allocator.alloc([]const u32, filler_pool.len);
    defer allocator.free(pool_const);
    for (filler_pool, 0..) |sl, i| pool_const[i] = sl;

    var trials = try allocator.alloc(NeedleTrialSpec, cfg.n_trials);
    var init_n: usize = 0;
    errdefer {
        for (trials[0..init_n]) |*t| t.deinit(allocator);
        allocator.free(trials);
    }

    var comb_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    const part_salt: u64 = switch (cfg.partition) {
        .development => 0x1111_2222_3333_4444,
        .confirmation => 0x9999_8888_7777_6666,
        .calibration => 0x5555_6666_7777_8888,
    };
    var rng = splitMix64(cfg.seed ^ part_salt);

    const open_user_ids = try encodeTemplateWrappedPrompt(allocator, bpe, "<|im_start|>user\n", .template);
    defer allocator.free(open_user_ids);
    const close_gen_ids = try encodeTemplateWrappedPrompt(allocator, bpe, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .template);
    defer allocator.free(close_gen_ids);

    for (0..cfg.n_trials) |ti| {
        // gcd(8, 3) == 1 -> visits all 24 (category, stratum) pairs uniformly!
        const cat = NeedleCategory.ALL[ti % NeedleCategory.ALL.len];
        const stratum = DistanceStratum.ALL[ti % DistanceStratum.ALL.len];
        const phase_pad = ti % cfg.block_size;

        rng = splitMix64(rng +% @as(u64, @intCast(ti + 1)));
        const tag_a = ENTITY_TAGS[(ti + @as(usize, @intCast(rng % ENTITY_TAGS.len))) % ENTITY_TAGS.len];
        const tag_b = ENTITY_TAGS[(ti + 7 + @as(usize, @intCast((rng >> 8) % ENTITY_TAGS.len))) % ENTITY_TAGS.len];
        const tag_c = ENTITY_TAGS[(ti + 13 + @as(usize, @intCast((rng >> 16) % ENTITY_TAGS.len))) % ENTITY_TAGS.len];
        const dist_tag = DISTRACTOR_TAGS[ti % DISTRACTOR_TAGS.len];

        rng = splitMix64(rng);
        const num1: u32 = 100_000 + @as(u32, @intCast(rng % 899_999));
        rng = splitMix64(rng);
        const num2: u32 = 100_000 + @as(u32, @intCast(rng % 899_999));
        rng = splitMix64(rng);
        const num3: u32 = 100_000 + @as(u32, @intCast(rng % 899_999));
        rng = splitMix64(rng);
        const dist_num1: u32 = 100_000 + @as(u32, @intCast(rng % 899_999));
        rng = splitMix64(rng);
        const dist_num2: u32 = 100_000 + @as(u32, @intCast(rng % 899_999));

        // Build category-specific needle texts, optional distractor texts, query text, and exact expected answer.
        var needle_texts: [3][]u8 = undefined;
        var n_needles: usize = 0;
        defer for (0..n_needles) |ni| allocator.free(needle_texts[ni]);

        var dist_texts: [2][]u8 = undefined;
        var n_dists: usize = 0;
        defer for (0..n_dists) |di| allocator.free(dist_texts[di]);

        var query_text: []u8 = undefined;
        defer allocator.free(query_text);
        var expected_answer: []u8 = undefined;
        errdefer allocator.free(expected_answer);

        switch (cat) {
            .single_needle => {
                needle_texts[0] = try std.fmt.allocPrint(allocator, "VERIFIED RECORD: The primary passkey for {s} is {d}. ", .{ tag_a, num1 });
                n_needles = 1;
                query_text = try std.fmt.allocPrint(allocator, "\n\nQuestion: What is the primary passkey for {s}? Reply with the 6-digit number only.", .{tag_a});
                expected_answer = try std.fmt.allocPrint(allocator, "{d}", .{num1});
            },
            .multi_needle => {
                const use_three = ((ti / NeedleCategory.ALL.len) % 2) == 1;
                needle_texts[0] = try std.fmt.allocPrint(allocator, "VERIFIED RECORD A: The vault code for {s} is {d}. ", .{ tag_a, num1 });
                needle_texts[1] = try std.fmt.allocPrint(allocator, "VERIFIED RECORD B: The vault code for {s} is {d}. ", .{ tag_b, num2 });
                if (use_three) {
                    needle_texts[2] = try std.fmt.allocPrint(allocator, "VERIFIED RECORD C: The vault code for {s} is {d}. ", .{ tag_c, num3 });
                    n_needles = 3;
                    query_text = try std.fmt.allocPrint(allocator, "\n\nQuestion: List the vault codes for {s}, {s}, and {s} in order separated by spaces only.", .{ tag_a, tag_b, tag_c });
                    expected_answer = try std.fmt.allocPrint(allocator, "{d} {d} {d}", .{ num1, num2, num3 });
                } else {
                    n_needles = 2;
                    query_text = try std.fmt.allocPrint(allocator, "\n\nQuestion: List the vault codes for {s} and {s} in order separated by a single space only.", .{ tag_a, tag_b });
                    expected_answer = try std.fmt.allocPrint(allocator, "{d} {d}", .{ num1, num2 });
                }
            },
            .multi_hop => {
                const relay_id = try std.fmt.allocPrint(allocator, "RELAY-{d}", .{1000 + (num1 % 8999)});
                defer allocator.free(relay_id);
                needle_texts[0] = try std.fmt.allocPrint(allocator, "ROUTING LINK: Station {s} forwards all telemetry to relay node {s}. ", .{ tag_a, relay_id });
                needle_texts[1] = try std.fmt.allocPrint(allocator, "RELAY CREDENTIAL: Relay node {s} authenticates with token {d}. ", .{ relay_id, num2 });
                n_needles = 2;
                dist_texts[0] = try std.fmt.allocPrint(allocator, "ROUTING LINK: Station {s} forwards telemetry to relay node RELAY-{d}. ", .{ dist_tag, 1000 + (dist_num1 % 8999) });
                n_dists = 1;
                query_text = try std.fmt.allocPrint(allocator, "\n\nQuestion: What authentication token is used by the relay node receiving telemetry from station {s}? Reply with the 6-digit number only.", .{tag_a});
                expected_answer = try std.fmt.allocPrint(allocator, "{d}", .{num2});
            },
            .distractors => {
                needle_texts[0] = try std.fmt.allocPrint(allocator, "ACTIVE ENTRY: The current confirmed key for {s} is {d}. ", .{ tag_a, num1 });
                n_needles = 1;
                dist_texts[0] = try std.fmt.allocPrint(allocator, "REVOKED ENTRY: The former expired key for {s} was {d}. ", .{ tag_a, dist_num1 });
                dist_texts[1] = try std.fmt.allocPrint(allocator, "ACTIVE ENTRY: The current confirmed key for {s} is {d}. ", .{ dist_tag, dist_num2 });
                n_dists = 2;
                query_text = try std.fmt.allocPrint(allocator, "\n\nQuestion: What is the current confirmed (non-revoked) key for {s}? Reply with the 6-digit number only.", .{tag_a});
                expected_answer = try std.fmt.allocPrint(allocator, "{d}", .{num1});
            },
            .paraphrase => {
                needle_texts[0] = try std.fmt.allocPrint(allocator, "SECURITY MEMO: The primary authorization cipher issued to vessel {s} is {d}. ", .{ tag_a, num1 });
                n_needles = 1;
                dist_texts[0] = try std.fmt.allocPrint(allocator, "SECURITY MEMO: The backup cipher issued to vessel {s} is {d}. ", .{ dist_tag, dist_num1 });
                n_dists = 1;
                query_text = try std.fmt.allocPrint(allocator, "\n\nQuestion: Which six-digit clearance passcode belongs to ship {s}? Reply with the number only.", .{tag_a});
                expected_answer = try std.fmt.allocPrint(allocator, "{d}", .{num1});
            },
            .code_symbol => {
                const fn_name = CODE_FUNCS[ti % CODE_FUNCS.len];
                const sym_const = try std.fmt.allocPrint(allocator, "K_{s}_{d}", .{ fn_name[0..@min(fn_name.len, 6)], ti % 97 });
                defer allocator.free(sym_const);
                const hex_val = num1 % 0xFFF0 + 0x10;
                needle_texts[0] = try std.fmt.allocPrint(allocator, "pub const {s}: u32 = 0x{X:0>4}; // used by {s}() ", .{ sym_const, hex_val, fn_name });
                needle_texts[1] = try std.fmt.allocPrint(allocator, "pub fn {s}(x: u32) u32 {{ return x ^ {s}; }} ", .{ fn_name, sym_const });
                n_needles = 2;
                query_text = try std.fmt.allocPrint(allocator, "\n\nQuestion: What hexadecimal literal (e.g. 0x1234) is assigned to constant {s} referenced by {s}? Reply with the hex literal only.", .{ sym_const, fn_name });
                expected_answer = try std.fmt.allocPrint(allocator, "0x{X:0>4}", .{hex_val});
            },
            .math_premises => {
                const a_val: i32 = @intCast(11 + (num1 % 79));
                const b_val: i32 = @intCast(13 + (num2 % 73));
                const sum_val = a_val + b_val;
                needle_texts[0] = try std.fmt.allocPrint(allocator, "PREMISE 1: For calibration series {s}, define alpha = {d}. ", .{ tag_a, a_val });
                needle_texts[1] = try std.fmt.allocPrint(allocator, "PREMISE 2: For calibration series {s}, define beta = {d}. ", .{ tag_a, b_val });
                n_needles = 2;
                query_text = try std.fmt.allocPrint(allocator, "\n\nQuestion: For calibration series {s}, compute alpha + beta. Reply with the exact integer only.", .{tag_a});
                expected_answer = try std.fmt.allocPrint(allocator, "{d}", .{sum_val});
            },
            .multilingual => {
                var code_buf: [16]u8 = undefined;
                const code_s = std.fmt.bufPrint(&code_buf, "{d}", .{num1}) catch unreachable;
                switch (ti % 4) {
                    0 => {
                        needle_texts[0] = try std.fmt.allocPrint(allocator, "ARCHIVNOTIZ [DE]: Der verifizierte Zugangscode fuer {s} lautet {s}. ", .{ tag_a, code_s });
                        query_text = try std.fmt.allocPrint(allocator, "\n\nWie lautet der verifizierte Zugangscode fuer {s}? Antworte nur mit dem exakten Code.", .{tag_a});
                    },
                    1 => {
                        needle_texts[0] = try std.fmt.allocPrint(allocator, "NOTE ARCHIVE [FR]: Le code d'acces verifie pour {s} est {s}. ", .{ tag_a, code_s });
                        query_text = try std.fmt.allocPrint(allocator, "\n\nQuel est le code d'acces verifie pour {s}? Reponds uniquement avec le code exact.", .{tag_a});
                    },
                    2 => {
                        needle_texts[0] = try std.fmt.allocPrint(allocator, "REGISTRO [ES]: El codigo de acceso verificado para {s} es {s}. ", .{ tag_a, code_s });
                        query_text = try std.fmt.allocPrint(allocator, "\n\nCual es el codigo de acceso verificado para {s}? Responde solo con el codigo exacto.", .{tag_a});
                    },
                    else => {
                        needle_texts[0] = try std.fmt.allocPrint(allocator, "記録 [JA]: {s} の認証パスコードは {s} です。 ", .{ tag_a, code_s });
                        query_text = try std.fmt.allocPrint(allocator, "\n\n{s} の認証パスコードは何ですか？正確なコードのみで答えてください。", .{tag_a});
                    },
                }
                n_needles = 1;
                expected_answer = try allocator.dupe(u8, code_s);
            },
        }

        // Tokenize pieces without adding spurious special tokens.
        var header_buf: std.ArrayList(u8) = .empty;
        defer header_buf.deinit(allocator);
        try header_buf.appendSlice(allocator, "Archive dossier");
        for (0..phase_pad) |pi| {
            try header_buf.appendSlice(allocator, if ((pi & 1) == 0) " alpha" else " beta");
        }
        try header_buf.appendSlice(allocator, ". ");
        const header_text_ids = try bpe.encodeNoSpecial(allocator, header_buf.items);
        defer allocator.free(header_text_ids);

        const query_text_ids = try bpe.encodeNoSpecial(allocator, query_text);
        defer allocator.free(query_text_ids);

        var needle_toks: [3][]u32 = undefined;
        var nt_init: usize = 0;
        defer for (0..nt_init) |ni| allocator.free(needle_toks[ni]);
        var total_needle_toks: usize = 0;
        for (0..n_needles) |ni| {
            needle_toks[ni] = try bpe.encodeNoSpecial(allocator, needle_texts[ni]);
            nt_init += 1;
            total_needle_toks += needle_toks[ni].len;
        }

        var dist_toks: [2][]u32 = undefined;
        var dt_init: usize = 0;
        defer for (0..dt_init) |di| allocator.free(dist_toks[di]);
        for (0..n_dists) |di| {
            dist_toks[di] = try bpe.encodeNoSpecial(allocator, dist_texts[di]);
            dt_init += 1;
        }

        const prefix_len = open_user_ids.len + header_text_ids.len;
        const suffix_len = query_text_ids.len + close_gen_ids.len;
        // Strict safety buffer guaranteeing every needle ends strictly outside local SWA W
        // AND every spanned block is strictly < eligibleRecallBlockCount(...).
        const safe_tail_reserve = cfg.swa_window + 2 * cfg.block_size + suffix_len;
        const inter_needle_gap = 2 * cfg.block_size;
        const min_hist_needed = total_needle_toks + (if (n_needles > 1) (n_needles - 1) * inter_needle_gap else 0) + 6 * cfg.block_size;
        if (cfg.target_prompt_tokens < prefix_len + min_hist_needed + safe_tail_reserve) {
            return error.ContextTooSmallForWindow;
        }

        // Historical region where needles may legally live: [prefix_len .. prefix_len + hist_region_len)
        const hist_region_len = cfg.target_prompt_tokens - prefix_len - safe_tail_reserve;
        const band_w = hist_region_len / 3;
        const needles_cluster_span = total_needle_toks + (if (n_needles > 1) (n_needles - 1) * inter_needle_gap else 0);
        const max_start_in_hist = if (hist_region_len > needles_cluster_span) hist_region_len - needles_cluster_span else 0;

        // Compute deterministic target start offset inside the selected stratum band:
        //   far  -> earliest third [0, band_w) (largest distance from query)
        //   mid  -> middle third   [band_w, 2*band_w)
        //   near -> latest third   [2*band_w, hist_region_len) (closest, still strictly outside W!)
        const raw_band_start: usize = switch (stratum) {
            .far => 0,
            .mid => band_w,
            .near => 2 * band_w,
        };
        const raw_band_end: usize = switch (stratum) {
            .far => band_w,
            .mid => 2 * band_w,
            .near => hist_region_len,
        };
        const band_start = @min(raw_band_start, max_start_in_hist);
        const band_avail = if (raw_band_end > band_start + needles_cluster_span)
            raw_band_end - band_start - needles_cluster_span
        else
            0;
        const jitter: usize = if (band_avail > 0) @intCast((rng >> 24) % @as(u64, @intCast(band_avail))) else 0;
        const first_needle_off = @min(band_start + jitter, max_start_in_hist);

        var toks: std.ArrayList(u32) = .empty;
        errdefer toks.deinit(allocator);
        try toks.ensureTotalCapacity(allocator, cfg.target_prompt_tokens + 64);

        try toks.appendSlice(allocator, open_user_ids);
        try toks.appendSlice(allocator, header_text_ids);

        var filler_cursor: usize = (ti * 3) % pool_const.len;
        try appendFillerTokens(allocator, &toks, pool_const, first_needle_off, &filler_cursor);

        const spans = try allocator.alloc(NeedleSpan, n_needles);
        errdefer allocator.free(spans);

        for (0..n_needles) |ni| {
            if (ni > 0) {
                try appendFillerTokens(allocator, &toks, pool_const, inter_needle_gap, &filler_cursor);
            }
            const s_pos = toks.items.len;
            try toks.appendSlice(allocator, needle_toks[ni]);
            const e_pos = toks.items.len;
            spans[ni] = .{ .start_tok = s_pos, .end_tok = e_pos };
        }

        // Place distractors in distinct later historical blocks (if room remains before query).
        const body_target_len = cfg.target_prompt_tokens - suffix_len;
        for (0..n_dists) |di| {
            if (toks.items.len + cfg.block_size + dist_toks[di].len < body_target_len) {
                try appendFillerTokens(allocator, &toks, pool_const, cfg.block_size, &filler_cursor);
                try toks.appendSlice(allocator, dist_toks[di]);
            }
        }

        // Pad remaining body up to `body_target_len` so final length is exact and needle_end < prompt_len - W.
        if (toks.items.len < body_target_len) {
            try appendFillerTokens(allocator, &toks, pool_const, body_target_len - toks.items.len, &filler_cursor);
        }

        try toks.appendSlice(allocator, query_text_ids);
        try toks.appendSlice(allocator, close_gen_ids);

        const prompt_slice = try toks.toOwnedSlice(allocator);
        errdefer allocator.free(prompt_slice);

        // Compute exact required blocks R and strictly verify needle_end_pos < prompt_len - W!
        const req_info = try computeAndVerifyRequiredBlocks(
            allocator,
            spans,
            prompt_slice.len,
            cfg.swa_window,
            cfg.block_size,
        );
        errdefer allocator.free(req_info.required_blocks);

        const p_sha = phase2_eval.hashTokenSliceHex(prompt_slice);
        comb_hasher.update(&p_sha);

        const trial_id = try std.fmt.allocPrint(allocator, "p5_g3_{s}_{d:0>4}", .{ @tagName(cfg.partition), ti });
        errdefer allocator.free(trial_id);
        const group_id = if (cfg.haystack_group_ids.len > 0)
            try allocator.dupe(u8, cfg.haystack_group_ids[ti % cfg.haystack_group_ids.len])
        else
            try std.fmt.allocPrint(allocator, "grp_{s}_{d:0>4}", .{ @tagName(cfg.partition), ti });
        errdefer allocator.free(group_id);

        trials[ti] = .{
            .trial_id = trial_id,
            .group_id = group_id,
            .category = cat,
            .stratum = stratum,
            .prompt_tokens = prompt_slice,
            .prompt_sha256 = p_sha,
            .expected_answer = expected_answer,
            .needle_spans = spans,
            .required_blocks = req_info.required_blocks,
            .eligible_blocks = req_info.eligible_blocks,
            .swa_window = cfg.swa_window,
            .block_size = cfg.block_size,
            .max_needle_end_pos = req_info.max_needle_end_pos,
            .min_needle_distance = prompt_slice.len - req_info.max_needle_end_pos,
            .phase_offset = spans[0].start_tok % cfg.block_size,
        };
        init_n += 1;
    }

    var comb_dig: [32]u8 = undefined;
    comb_hasher.final(&comb_dig);

    return .{
        .allocator = allocator,
        .partition = cfg.partition,
        .seed = cfg.seed,
        .target_prompt_tokens = cfg.target_prompt_tokens,
        .swa_window = cfg.swa_window,
        .block_size = cfg.block_size,
        .trials = trials,
        .combined_prompt_sha256 = phase4_corpus.digestToHex(comb_dig),
        .haystack_source_sha256 = haystack_sha,
    };
}

// ============================================================================
// 4. Pure-CPU Evaluation, CIs & §9.3 Gate Evaluator (`evaluateNeedleOutcomes`)
// ============================================================================

pub const CandidateTrialOutcome = struct {
    trial_id: []const u8,
    prompt_sha256: [64]u8,
    predicted_text: []const u8,
    /// Candidate's actual selected block IDs `S` (top-K, deduplicated during scoring).
    selected_blocks: []const u32,
    ckv_hits: u64 = 0,
    ckv_misses: u64 = 0,
    ckv_bg_demoted_misses: u64 = 0,
    ckv_evictions: u64 = 0,
    ckv_fallback_blocks: u64 = 0,
    recall_blocks_materialized: u64 = 0,
    recall_blocks_reused: u64 = 0,
    lower_enc_decode_dispatches: u64 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    emitted_tokens: usize = 0,
};

pub const NativeTrialOutcome = struct {
    trial_id: []const u8,
    prompt_sha256: [64]u8,
    predicted_text: []const u8,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    emitted_tokens: usize = 0,
};

pub const RetrievalGateThresholds = struct {
    /// §9.3 primary thresholds: RecBlk@K >= 90%, answer >= 80%, C - N >= -10pp, all_required >= 80%.
    min_rec_blk: f64 = 0.90,
    min_answer_acc: f64 = 0.80,
    min_paired_diff_pp: f64 = -10.0,
    min_all_required: f64 = 0.80,
    /// Lower confidence bound thresholds (checked when `enforce_ci_lower_bounds == true`).
    enforce_ci_lower_bounds: bool = true,
    min_rec_blk_ci_lo: f64 = 0.85,
    min_answer_ci_lo: f64 = 0.75,
    min_paired_diff_ci_lo_pp: f64 = -10.0,
    min_all_required_ci_lo: f64 = 0.75,
    require_zero_lower_enc_disp: bool = true,
    fail_on_underpowered: bool = false,
};

pub const SliceBreakdown = struct {
    n_trials: usize = 0,
    mean_rec_blk: f64 = 0.0,
    all_required_count: usize = 0,
    all_required_rate: f64 = 0.0,
    cand_ans_pass: usize = 0,
    cand_ans_rate: f64 = 0.0,
    has_native: bool = false,
    native_ans_pass: usize = 0,
    native_ans_rate: f64 = 0.0,
    paired_diff_pp: f64 = 0.0,
    cand_wilson_95: ?phase5_stats.WilsonCi = null,
    all_req_wilson_95: ?phase5_stats.WilsonCi = null,
};

pub const CacheTelemetryTotals = struct {
    ckv_hits: u64 = 0,
    ckv_misses: u64 = 0,
    ckv_bg_demoted_misses: u64 = 0,
    ckv_evictions: u64 = 0,
    ckv_fallback_blocks: u64 = 0,
    recall_blocks_materialized: u64 = 0,
    recall_blocks_reused: u64 = 0,
    lower_enc_decode_dispatches: u64 = 0,

    pub fn ckvHitRate(self: CacheTelemetryTotals) f64 {
        const tot = self.ckv_hits + self.ckv_misses;
        if (tot == 0) return 0.0;
        return @as(f64, @floatFromInt(self.ckv_hits)) / @as(f64, @floatFromInt(tot));
    }
};

pub const NeedleEvalReport = struct {
    n_trials: usize,
    retrieval: phase5_stats.RetrievalRecallReport,
    cand_answer: phase5_stats.ClusteredBinaryReport,
    paired_answer: ?phase5_stats.PairedBinaryAccuracyReport,
    by_stratum: [DistanceStratum.ALL.len]SliceBreakdown,
    by_category: [NeedleCategory.ALL.len]SliceBreakdown,
    cache: CacheTelemetryTotals,
    mean_prefill_ms: f64,
    mean_decode_tok_s: f64,
    native_mean_prefill_ms: f64,
    native_mean_decode_tok_s: f64,
    gate: phase5_stats.IntersectionUnionGateResult,
    rec_blk_passed: bool,
    all_required_passed: bool,
    cand_answer_passed: bool,
    paired_diff_passed: bool,
    lower_enc_passed: bool,
    combined_prompt_sha256: [64]u8,
};

/// Pure-CPU evaluator aggregating candidate & optional native needle outcomes across
/// `RecBlk@K`, `1[R ⊆ S]`, frozen exact normalized answer accuracy, paired `C - N` (pp),
/// distance strata, all 8 categories, cache telemetry, Wilson + trial/group cluster-bootstrap
/// 95% CIs via `phase5_stats`, and the §9.3 intersection-union gate check.
pub fn evaluateNeedleOutcomes(
    allocator: std.mem.Allocator,
    trials: []const NeedleTrialSpec,
    cand_outcomes: []const CandidateTrialOutcome,
    native_outcomes_opt: ?[]const NativeTrialOutcome,
    thresholds: RetrievalGateThresholds,
    boot_cfg: phase5_stats.BootstrapConfig,
) !NeedleEvalReport {
    if (trials.len == 0) return error.ZeroTrials;
    if (cand_outcomes.len != trials.len) return error.TrialCountMismatch;
    if (native_outcomes_opt) |nat| {
        if (nat.len != trials.len) return error.TrialCountMismatch;
    }

    const ret_trials = try allocator.alloc(phase5_stats.RetrievalTrial, trials.len);
    defer allocator.free(ret_trials);
    const bin_trials = try allocator.alloc(phase5_stats.BinaryTrial, trials.len);
    defer allocator.free(bin_trials);
    const paired_trials = try allocator.alloc(phase5_stats.PairedBinaryTrial, trials.len);
    defer allocator.free(paired_trials);

    var by_stratum: [DistanceStratum.ALL.len]SliceBreakdown = @splat(.{});
    var by_category: [NeedleCategory.ALL.len]SliceBreakdown = @splat(.{});
    var strat_rec_sum: [DistanceStratum.ALL.len]f64 = @splat(0.0);
    var cat_rec_sum: [NeedleCategory.ALL.len]f64 = @splat(0.0);

    var cache: CacheTelemetryTotals = .{};
    var sum_pref_ms: f64 = 0.0;
    var sum_dec_ms: f64 = 0.0;
    var sum_emit: usize = 0;
    var nat_sum_pref_ms: f64 = 0.0;
    var nat_sum_dec_ms: f64 = 0.0;
    var nat_sum_emit: usize = 0;

    var comb_hasher = std.crypto.hash.sha2.Sha256.init(.{});

    for (trials, cand_outcomes, 0..) |tr, co, i| {
        if (!std.mem.eql(u8, &tr.prompt_sha256, &co.prompt_sha256)) {
            return error.TrialPromptMismatch;
        }
        if (thresholds.require_zero_lower_enc_disp and co.lower_enc_decode_dispatches > 0) {
            return error.LowerEncoderDispatchedInRecGen;
        }
        comb_hasher.update(&tr.prompt_sha256);

        const rec_sc = try phase5_stats.scoreRetrievalTrial(allocator, tr.required_blocks, co.selected_blocks);
        const cand_ok = try scoreExactNormalizedAnswer(allocator, co.predicted_text, tr.expected_answer);

        ret_trials[i] = .{
            .trial_id = tr.trial_id,
            .group_id = tr.group_id,
            .required_blocks = tr.required_blocks,
            .selected_blocks = co.selected_blocks,
        };
        bin_trials[i] = .{
            .trial_id = tr.trial_id,
            .group_id = tr.group_id,
            .passed = cand_ok,
        };

        var nat_ok = false;
        if (native_outcomes_opt) |nat| {
            const no = nat[i];
            if (!std.mem.eql(u8, &tr.prompt_sha256, &no.prompt_sha256)) {
                return error.TrialPromptMismatch;
            }
            nat_ok = try scoreExactNormalizedAnswer(allocator, no.predicted_text, tr.expected_answer);
            nat_sum_pref_ms += no.prefill_ms;
            nat_sum_dec_ms += no.decode_ms;
            nat_sum_emit += no.emitted_tokens;
            paired_trials[i] = .{
                .trial_id = tr.trial_id,
                .group_id = tr.group_id,
                .native_passed = nat_ok,
                .candidate_passed = cand_ok,
            };
        }

        // Accumulate stratum & category breakdowns.
        const si = tr.stratum.idx();
        by_stratum[si].n_trials += 1;
        strat_rec_sum[si] += rec_sc.rec_blk_at_k;
        if (rec_sc.all_required_exact) by_stratum[si].all_required_count += 1;
        if (cand_ok) by_stratum[si].cand_ans_pass += 1;
        if (native_outcomes_opt != null) {
            by_stratum[si].has_native = true;
            if (nat_ok) by_stratum[si].native_ans_pass += 1;
        }

        const ci = tr.category.idx();
        by_category[ci].n_trials += 1;
        cat_rec_sum[ci] += rec_sc.rec_blk_at_k;
        if (rec_sc.all_required_exact) by_category[ci].all_required_count += 1;
        if (cand_ok) by_category[ci].cand_ans_pass += 1;
        if (native_outcomes_opt != null) {
            by_category[ci].has_native = true;
            if (nat_ok) by_category[ci].native_ans_pass += 1;
        }

        cache.ckv_hits += co.ckv_hits;
        cache.ckv_misses += co.ckv_misses;
        cache.ckv_bg_demoted_misses += co.ckv_bg_demoted_misses;
        cache.ckv_evictions += co.ckv_evictions;
        cache.ckv_fallback_blocks += co.ckv_fallback_blocks;
        cache.recall_blocks_materialized += co.recall_blocks_materialized;
        cache.recall_blocks_reused += co.recall_blocks_reused;
        cache.lower_enc_decode_dispatches += co.lower_enc_decode_dispatches;

        sum_pref_ms += co.prefill_ms;
        sum_dec_ms += co.decode_ms;
        sum_emit += co.emitted_tokens;
    }

    for (0..DistanceStratum.ALL.len) |si| {
        const b = &by_stratum[si];
        if (b.n_trials == 0) continue;
        const nf: f64 = @floatFromInt(b.n_trials);
        b.mean_rec_blk = strat_rec_sum[si] / nf;
        b.all_required_rate = @as(f64, @floatFromInt(b.all_required_count)) / nf;
        b.cand_ans_rate = @as(f64, @floatFromInt(b.cand_ans_pass)) / nf;
        b.cand_wilson_95 = try phase5_stats.wilson95Ci(b.cand_ans_pass, b.n_trials);
        b.all_req_wilson_95 = try phase5_stats.wilson95Ci(b.all_required_count, b.n_trials);
        if (b.has_native) {
            b.native_ans_rate = @as(f64, @floatFromInt(b.native_ans_pass)) / nf;
            b.paired_diff_pp = 100.0 * (b.cand_ans_rate - b.native_ans_rate);
        }
    }

    for (0..NeedleCategory.ALL.len) |ci| {
        const b = &by_category[ci];
        if (b.n_trials == 0) continue;
        const nf: f64 = @floatFromInt(b.n_trials);
        b.mean_rec_blk = cat_rec_sum[ci] / nf;
        b.all_required_rate = @as(f64, @floatFromInt(b.all_required_count)) / nf;
        b.cand_ans_rate = @as(f64, @floatFromInt(b.cand_ans_pass)) / nf;
        b.cand_wilson_95 = try phase5_stats.wilson95Ci(b.cand_ans_pass, b.n_trials);
        b.all_req_wilson_95 = try phase5_stats.wilson95Ci(b.all_required_count, b.n_trials);
        if (b.has_native) {
            b.native_ans_rate = @as(f64, @floatFromInt(b.native_ans_pass)) / nf;
            b.paired_diff_pp = 100.0 * (b.cand_ans_rate - b.native_ans_rate);
        }
    }

    const retrieval_rep = try phase5_stats.evaluateRetrievalRecall(allocator, ret_trials, boot_cfg);
    const cand_ans_rep = try phase5_stats.evaluateClusteredBinaryRate(allocator, bin_trials, boot_cfg);
    const paired_rep_opt: ?phase5_stats.PairedBinaryAccuracyReport = if (native_outcomes_opt != null)
        try phase5_stats.evaluatePairedBinaryAccuracy(allocator, paired_trials, boot_cfg)
    else
        null;

    // §9.3 Gate checks (point estimate AND lower CI bound when enforced)
    const rec_blk_ok = (retrieval_rep.mean_rec_blk_at_k >= thresholds.min_rec_blk) and
        (!thresholds.enforce_ci_lower_bounds or retrieval_rep.rec_blk_one_sided_95_lo >= thresholds.min_rec_blk_ci_lo);

    const all_req_ok = (retrieval_rep.all_required_exact_rate >= thresholds.min_all_required) and
        (!thresholds.enforce_ci_lower_bounds or retrieval_rep.all_required_one_sided_95_lo >= thresholds.min_all_required_ci_lo);

    const cand_ans_ci_lo = @min(cand_ans_rep.one_sided_95_lo, cand_ans_rep.wilson_95.ci95_lo);
    const cand_ans_ok = (cand_ans_rep.rate >= thresholds.min_answer_acc) and
        (!thresholds.enforce_ci_lower_bounds or cand_ans_ci_lo >= thresholds.min_answer_ci_lo);

    const paired_ok = if (paired_rep_opt) |pr|
        (pr.diff_pp >= thresholds.min_paired_diff_pp) and
            (!thresholds.enforce_ci_lower_bounds or pr.one_sided_95_lo_pp >= thresholds.min_paired_diff_ci_lo_pp)
    else
        true;

    const low_enc_ok = (!thresholds.require_zero_lower_enc_disp) or (cache.lower_enc_decode_dispatches == 0);

    var comps: [5]phase5_stats.GateComponent = undefined;
    var n_comps: usize = 0;

    comps[n_comps] = .{
        .name = "rec_blk_at_k",
        .kind = .retrieval_recall,
        .passed = rec_blk_ok,
        .observed_value = retrieval_rep.mean_rec_blk_at_k,
        .threshold_value = thresholds.min_rec_blk,
        .ci_bound = retrieval_rep.rec_blk_one_sided_95_lo,
        .underpowered = retrieval_rep.underpowered,
        .required = true,
    };
    n_comps += 1;

    comps[n_comps] = .{
        .name = "all_required_exact",
        .kind = .all_required_exact,
        .passed = all_req_ok,
        .observed_value = retrieval_rep.all_required_exact_rate,
        .threshold_value = thresholds.min_all_required,
        .ci_bound = retrieval_rep.all_required_one_sided_95_lo,
        .underpowered = retrieval_rep.underpowered,
        .required = true,
    };
    n_comps += 1;

    comps[n_comps] = .{
        .name = "candidate_answer_exact",
        .kind = .capability_accuracy,
        .passed = cand_ans_ok,
        .observed_value = cand_ans_rep.rate,
        .threshold_value = thresholds.min_answer_acc,
        .ci_bound = cand_ans_ci_lo,
        .underpowered = cand_ans_rep.underpowered,
        .required = true,
    };
    n_comps += 1;

    if (paired_rep_opt) |pr| {
        comps[n_comps] = .{
            .name = "paired_answer_c_minus_n_pp",
            .kind = .capability_accuracy,
            .passed = paired_ok,
            .observed_value = pr.diff_pp,
            .threshold_value = thresholds.min_paired_diff_pp,
            .ci_bound = pr.one_sided_95_lo_pp,
            .underpowered = pr.underpowered,
            .required = true,
        };
        n_comps += 1;
    }

    comps[n_comps] = .{
        .name = "recgen_zero_lower_enc_disp",
        .kind = .custom,
        .passed = low_enc_ok,
        .observed_value = @floatFromInt(cache.lower_enc_decode_dispatches),
        .threshold_value = 0.0,
        .ci_bound = 0.0,
        .underpowered = false,
        .required = thresholds.require_zero_lower_enc_disp,
    };
    n_comps += 1;

    const gate_res = try phase5_stats.evaluateIntersectionUnionGate(comps[0..n_comps], .{
        .fail_on_underpowered = thresholds.fail_on_underpowered,
    });

    var comb_dig: [32]u8 = undefined;
    comb_hasher.final(&comb_dig);
    const nf: f64 = @floatFromInt(trials.len);

    return .{
        .n_trials = trials.len,
        .retrieval = retrieval_rep,
        .cand_answer = cand_ans_rep,
        .paired_answer = paired_rep_opt,
        .by_stratum = by_stratum,
        .by_category = by_category,
        .cache = cache,
        .mean_prefill_ms = sum_pref_ms / nf,
        .mean_decode_tok_s = if (sum_dec_ms > 0.0) (@as(f64, @floatFromInt(sum_emit)) * 1000.0) / sum_dec_ms else 0.0,
        .native_mean_prefill_ms = if (native_outcomes_opt != null) nat_sum_pref_ms / nf else 0.0,
        .native_mean_decode_tok_s = if (native_outcomes_opt != null and nat_sum_dec_ms > 0.0)
            (@as(f64, @floatFromInt(nat_sum_emit)) * 1000.0) / nat_sum_dec_ms
        else
            0.0,
        .gate = gate_res,
        .rec_blk_passed = rec_blk_ok,
        .all_required_passed = all_req_ok,
        .cand_answer_passed = cand_ans_ok,
        .paired_diff_passed = paired_ok,
        .lower_enc_passed = low_enc_ok,
        .combined_prompt_sha256 = phase4_corpus.digestToHex(comb_dig),
    };
}

// ============================================================================
// 5. Atomic Phase V Ledger Formatting (P5-G3.3)
// ============================================================================

pub fn formatRetrievalLedgerRecord(
    allocator: std.mem.Allocator,
    run_id: []const u8,
    utc: []const u8,
    model_label: []const u8,
    partition: phase4_corpus.PartitionKind,
    repr_label: []const u8,
    controlled_trace: bool,
    target_prompt_tokens: usize,
    swa_window: usize,
    block_size: usize,
    recall_k: u32,
    router_mode: generation.SparseRouterMode,
    bg_mode: generation.OneSoftmaxBgMode,
    seed: u64,
    haystack_sha: [64]u8,
    lock_sha_opt: ?[64]u8,
    report: *const NeedleEvalReport,
) ![]u8 {
    var rec: std.ArrayList(u8) = .empty;
    errdefer rec.deinit(allocator);

    try rec.appendSlice(allocator, "{\"run_id\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, run_id);
    try rec.appendSlice(allocator, ",\"gate\":\"P5-G3.3\",\"record_kind\":\"needle_retrieval\",\"utc\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, utc);
    try rec.appendSlice(allocator, ",\"model\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, model_label);
    try rec.appendSlice(allocator, ",\"partition\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, @tagName(partition));
    try rec.appendSlice(allocator, ",\"repr_mode\":");
    try serve.template.appendJsonQuotedString(&rec, allocator, repr_label);
    try rec.print(
        allocator,
        ",\"controlled_trace\":{},\"load_drafter\":false,\"prompt_len\":{d},\"swa_window\":{d},\"block_size\":{d},\"recall_k\":{d},\"router\":\"{s}\",\"bg\":\"{s}\",\"seed\":{d},\"n_trials\":{d},\"combined_prompt_sha256\":\"{s}\",\"haystack_sha256\":\"{s}\"",
        .{
            controlled_trace,
            target_prompt_tokens,
            swa_window,
            block_size,
            recall_k,
            @tagName(router_mode),
            @tagName(bg_mode),
            seed,
            report.n_trials,
            report.combined_prompt_sha256,
            haystack_sha,
        },
    );
    if (lock_sha_opt) |lsha| {
        try rec.print(allocator, ",\"promotion_lock_sha256\":\"{s}\"", .{lsha});
    }

    try rec.print(
        allocator,
        ",\"rec_blk_at_k\":{d:.6},\"rec_blk_ci95_lo\":{d:.6},\"rec_blk_ci95_hi\":{d:.6},\"rec_blk_one_sided_95_lo\":{d:.6},\"all_required_rate\":{d:.6},\"all_required_ci95_lo\":{d:.6},\"all_required_ci95_hi\":{d:.6},\"all_required_wilson_lo\":{d:.6},\"all_required_wilson_hi\":{d:.6},\"cand_answer_rate\":{d:.6},\"cand_answer_ci95_lo\":{d:.6},\"cand_answer_ci95_hi\":{d:.6},\"cand_answer_wilson_lo\":{d:.6},\"cand_answer_wilson_hi\":{d:.6}",
        .{
            report.retrieval.mean_rec_blk_at_k,
            report.retrieval.rec_blk_ci95_lo,
            report.retrieval.rec_blk_ci95_hi,
            report.retrieval.rec_blk_one_sided_95_lo,
            report.retrieval.all_required_exact_rate,
            report.retrieval.all_required_ci95_lo,
            report.retrieval.all_required_ci95_hi,
            report.retrieval.all_required_wilson_95.ci95_lo,
            report.retrieval.all_required_wilson_95.ci95_hi,
            report.cand_answer.rate,
            report.cand_answer.ci95_lo,
            report.cand_answer.ci95_hi,
            report.cand_answer.wilson_95.ci95_lo,
            report.cand_answer.wilson_95.ci95_hi,
        },
    );

    if (report.paired_answer) |pr| {
        try rec.print(
            allocator,
            ",\"native_answer_rate\":{d:.6},\"native_answer_wilson_lo\":{d:.6},\"native_answer_wilson_hi\":{d:.6},\"paired_diff_pp\":{d:.4},\"paired_diff_ci95_lo_pp\":{d:.4},\"paired_diff_ci95_hi_pp\":{d:.4},\"paired_diff_one_sided_95_lo_pp\":{d:.4},\"discordant_cand_only\":{d},\"discordant_native_only\":{d}",
            .{
                pr.native_rate,
                pr.native_wilson_95.ci95_lo,
                pr.native_wilson_95.ci95_hi,
                pr.diff_pp,
                pr.ci95_lo_pp,
                pr.ci95_hi_pp,
                pr.one_sided_95_lo_pp,
                pr.n_cand_only,
                pr.n_native_only,
            },
        );
    }

    try rec.print(
        allocator,
        ",\"cache\":{{\"ckv_hits\":{d},\"ckv_misses\":{d},\"ckv_bg_demoted_misses\":{d},\"ckv_evictions\":{d},\"ckv_fallback_blocks\":{d},\"ckv_hit_rate\":{d:.6},\"recall_mat\":{d},\"recall_reuse\":{d}}},\"lower_enc_disp\":{d},\"mean_prefill_ms\":{d:.2},\"mean_decode_tok_s\":{d:.3}",
        .{
            report.cache.ckv_hits,
            report.cache.ckv_misses,
            report.cache.ckv_bg_demoted_misses,
            report.cache.ckv_evictions,
            report.cache.ckv_fallback_blocks,
            report.cache.ckvHitRate(),
            report.cache.recall_blocks_materialized,
            report.cache.recall_blocks_reused,
            report.cache.lower_enc_decode_dispatches,
            report.mean_prefill_ms,
            report.mean_decode_tok_s,
        },
    );

    try rec.appendSlice(allocator, ",\"strata\":{");
    for (DistanceStratum.ALL, 0..) |st, i| {
        const b = report.by_stratum[st.idx()];
        if (i > 0) try rec.append(allocator, ',');
        try rec.print(
            allocator,
            "\"{s}\":{{\"n\":{d},\"rec_blk\":{d:.4},\"all_req\":{d:.4},\"cand_ans\":{d:.4},\"native_ans\":{d:.4},\"diff_pp\":{d:.2}}}",
            .{ st.name(), b.n_trials, b.mean_rec_blk, b.all_required_rate, b.cand_ans_rate, b.native_ans_rate, b.paired_diff_pp },
        );
    }
    try rec.appendSlice(allocator, "},\"categories\":{");
    for (NeedleCategory.ALL, 0..) |cat, i| {
        const b = report.by_category[cat.idx()];
        if (i > 0) try rec.append(allocator, ',');
        try rec.print(
            allocator,
            "\"{s}\":{{\"n\":{d},\"rec_blk\":{d:.4},\"all_req\":{d:.4},\"cand_ans\":{d:.4},\"native_ans\":{d:.4},\"diff_pp\":{d:.2}}}",
            .{ cat.name(), b.n_trials, b.mean_rec_blk, b.all_required_rate, b.cand_ans_rate, b.native_ans_rate, b.paired_diff_pp },
        );
    }
    try rec.print(
        allocator,
        "}},\"gate_passed\":{},\"status\":\"{s}\"}}",
        .{ report.gate.overall_passed, if (report.gate.overall_passed) "PASS" else "FAIL" },
    );

    return rec.toOwnedSlice(allocator);
}

// ============================================================================
// 6. Confirmation Lock Guard & Metal GPU Harness (`--phase5-mode g3_needles`)
// ============================================================================

pub const G3NeedleCliConfig = struct {
    hf_dir: []const u8 = "zig-out/hf-cache/Qwen3.8-27B",
    native_hint8_rfrt_path: ?[]const u8 = null,
    photon_rfrt_path: ?[]const u8 = null,
    ledger_out_path: []const u8 = DEFAULT_PHASE5_LEDGER_PATH,
    run_id: []const u8 = "p5_g3_needles",
    model_label: []const u8 = "p5_photon",
    partition: phase4_corpus.PartitionKind = .development,
    promotion_lock_path: ?[]const u8 = null,
    haystack_manifest_path: ?[]const u8 = null,
    haystack_suite_name: []const u8 = "1k",
    n_trials: usize = DEFAULT_DEV_TRIALS,
    target_prompt_tokens: usize = 2048,
    max_new_tokens: usize = 24,
    max_context_tokens: usize = 4096,
    swa_window: u32 = 128,
    swa_window_explicit: bool = false,
    block_size: u32 = 16,
    block_size_explicit: bool = false,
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
    repr_ablation: ReprAblationSuite = .single_op,
    controlled_route_trace: bool = true,
    bootstrap_replicates: usize = phase5_stats.DEFAULT_BOOTSTRAP_REPLICATES,
    seed: u64 = DEFAULT_NEEDLE_SEED,
    thresholds: RetrievalGateThresholds = .{},
    load_drafter: bool = false,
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
    p6_router_subblock_count: u32 = 1,
    p6_router_shortlist_alpha: u32 = 4,
    p6_router_submodular_tau: f32 = 0.75,
    p6_router_adaptive_cov_thresh: f32 = 0.0,
    p6_router_k_min: u32 = 16,
    p6_router_evicted_slack_bias: f32 = 0.0,
    p6_causal_turn_trigger_tokens: []const u32 = &.{},
    p6_router_sticky_gamma: f32 = 0.85,
    p6_router_sticky_beta: f32 = 0.0,
    p6_router_xlayer_alpha: f32 = 0.0,
    p6_prefill_route_q: u32 = 0,
    p6_shortlist_resident_backfill: bool = false,
    p6_norm_resident_only: bool = false,
    p6_sticky_resident_only: bool = false,
    p6_retention_policy: ?generation.session.P6RetentionPolicy = null,
    p7_sdpa_opt_stage: u8 = 0,
    p7_profile_prefill_stages: bool = false,
    p7_fast_prefill: bool = false,
    p6_bg_expand_budget: u32 = 0,
    p6_decode_router_refresh: u32 = 1,
    include_assistant_eos: bool = false,
    measurement_mode: []const u8 = "direct_monotonic",
    build_git_sha: ?[]const u8 = null,
    build_flags: ?[]const u8 = null,
    binary_path: ?[]const u8 = null,
    release_lower_enc_weights: bool = false,
};

/// Resolves effective `(swa_window, block_size)` against a PHOTON RFRT checkpoint's true
/// `local_swa_window` and `metaContextSize()` (`B = prod(chunk_sizes)`):
/// - Adopts checkpoint `W`/`B` when not explicitly overridden on the CLI.
/// - Fails closed if `eff_swa < ckpt_swa` (would place needles inside the real SWA window!)
///   or if `eff_blk != ckpt_blk` (would misalign required block IDs `R` against recall blocks!).
pub fn resolveCheckpointWindowAndBlock(
    cfg_swa_window: u32,
    swa_window_explicit: bool,
    cfg_block_size: u32,
    block_size_explicit: bool,
    ckpt_swa_window: u32,
    ckpt_meta_block_size: u32,
) RetrievalError!struct { swa_window: u32, block_size: u32 } {
    const eff_swa: u32 = if (!swa_window_explicit and ckpt_swa_window > 0) ckpt_swa_window else cfg_swa_window;
    const eff_blk: u32 = if (!block_size_explicit and ckpt_meta_block_size > 0) ckpt_meta_block_size else cfg_block_size;
    if (eff_blk == 0) return error.InvalidBlockSize;
    if (ckpt_swa_window > 0 and eff_swa < ckpt_swa_window) return error.CheckpointWindowMismatch;
    if (ckpt_meta_block_size > 0 and eff_blk != ckpt_meta_block_size) return error.CheckpointBlockSizeMismatch;
    return .{ .swa_window = eff_swa, .block_size = eff_blk };
}

fn verifyG3OperatingPointMatchesLock(op: phase5_lock.OperatingPointLock, cfg: G3NeedleCliConfig) !void {
    if (op.load_drafter or cfg.load_drafter) return error.DrafterMustBeDisabled;
    if (cfg.native_hint8_rfrt_path != null and cfg.photon_rfrt_path == null) {
        var nat_op = op;
        nat_op.load_drafter = cfg.load_drafter;
        nat_op.seed = cfg.seed;
        nat_op.measurement_mode = cfg.measurement_mode;
        nat_op.native_prefill_chunk = std.math.cast(u32, cfg.native_prefill_chunk) orelse return error.InvalidPromotionLock;
        nat_op.include_assistant_eos = cfg.include_assistant_eos;
        return phase5_lock.verifyOperatingPointMatchesLock(op, nat_op);
    }
    const eff_swa: u32 = cfg.p5_swa_w orelse cfg.swa_window;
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
    const rt_op = phase5_lock.OperatingPointLock{
        .prefill_mode = @tagName(cfg.p5_prefill_mode),
        .decode_mode = "rec_gen",
        .swa_window = eff_swa,
        .block_size = cfg.block_size,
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
    return phase5_lock.verifyOperatingPointMatchesLock(op, rt_op);
}

/// Enforces all fail-closed Phase V invariants before executing needle retrieval trials:
/// - `load_drafter == false`
/// - `phase4_ledger.jsonl` protection
/// - On `.confirmation` partition: requires verified `phase5_promotion_lock.json`,
///   `n_trials >= 100`, forbids diagnostic oracle modes (`exact_kv`, `needle_oracle`, `fixed_trace`),
///   and verifies tokenizer + RFRT checkpoint hashes + `expected_run_id` + `expected_ledger_path` + `op` bindings.
pub fn validateG3RunPolicy(
    allocator: std.mem.Allocator,
    io: Io,
    cfg: G3NeedleCliConfig,
    assets_opt: ?phase5_corpus.ChatAssetHashes,
) !?[64]u8 {
    if (cfg.load_drafter) return error.DrafterMustBeDisabled;
    try validatePhase5LedgerPath(cfg.ledger_out_path);
    if (cfg.n_trials == 0) return error.ZeroTrials;
    if (cfg.block_size == 0) return error.InvalidBlockSize;

    if (cfg.partition == .confirmation) {
        if (cfg.n_trials < MIN_CONFIRMATION_TRIALS) return error.ConfirmationMinTrialsNotMet;
        if (cfg.recall_repr_mode.isDiagnosticOracle() or
            cfg.router_mode.isDiagnosticOracle() or
            cfg.repr_ablation == .exact_kv or
            cfg.repr_ablation == .all_controlled)
        {
            return error.OracleModeForbiddenOnConfirmation;
        }
        const lock_path = cfg.promotion_lock_path orelse return error.ConfirmationRequiresPromotionLock;
        var lock = try phase5_lock.loadAndVerifyPromotionLockFile(allocator, io, lock_path);
        defer lock.deinit();

        try phase5_lock.verifyOptionalBuildIdentity(allocator, io, &lock.spec, cfg.build_git_sha, cfg.build_flags, cfg.binary_path);
        try verifyG3OperatingPointMatchesLock(lock.spec.op, cfg);
        if (!phase5_lock.matchesExpectedRunId(lock.spec.expected_run_id, cfg.run_id)) {
            return error.RunIdMismatch;
        }
        if (!std.mem.eql(u8, lock.spec.expected_ledger_path, cfg.ledger_out_path)) {
            return error.LedgerPathMismatch;
        }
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

fn greedyArgmaxChecked(logits: []const f32) !u32 {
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

fn isStopToken(tok: u32, eos_opt: ?u32, im_end_opt: ?u32) bool {
    if (eos_opt) |e| if (tok == e) return true;
    if (im_end_opt) |ie| if (tok == ie) return true;
    return false;
}

fn findAddedTokenId(bpe: *const model.BpeTokenizer, content: []const u8) ?u32 {
    for (bpe.added_tokens) |at| {
        if (std.mem.eql(u8, at.content, content)) return at.id;
    }
    return null;
}

fn runNativeNeedlesMetal(
    allocator: std.mem.Allocator,
    io: Io,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    rfrt_path: []const u8,
    bpe: *const model.BpeTokenizer,
    trials: []const NeedleTrialSpec,
    cfg: G3NeedleCliConfig,
) !struct { outcomes: []NativeTrialOutcome, texts: [][]u8 } {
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

    var max_p: usize = 0;
    for (trials) |t| max_p = @max(max_p, t.prompt_tokens.len);
    const pref_chunk: usize = if (cfg.native_prefill_chunk > 0) cfg.native_prefill_chunk else if (max_p >= 512) 512 else 64;

    var sess = try qwen38.Qwen38MetalSession.init(allocator, device, photon_kernels, &q38_kernels, &int8_kernels, &loaded.weights, .{
        .max_seq = max_p + cfg.max_new_tokens + 64,
        .max_prefill_chunk = pref_chunk,
        .kv_precision = cfg.native_kv_precision,
        .use_wy_prefill = true,
        .max_verify_tokens = 1,
    });
    defer sess.deinit();

    const outcomes = try allocator.alloc(NativeTrialOutcome, trials.len);
    errdefer allocator.free(outcomes);
    const texts = try allocator.alloc([]u8, trials.len);
    var t_init: usize = 0;
    errdefer {
        for (texts[0..t_init]) |s| allocator.free(s);
        allocator.free(texts);
    }

    const gen_toks = try allocator.alloc(u32, cfg.max_new_tokens);
    defer allocator.free(gen_toks);

    const eos_opt = bpe.eosId();
    const im_end_opt = findAddedTokenId(bpe, "<|im_end|>");

    for (trials, 0..) |tr, i| {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

        sess.reset();
        const t_p0 = nowNs();
        var lg = try sess.prefill(tr.prompt_tokens);
        const pref_ms = elapsedMs(t_p0);

        const t_d0 = nowNs();
        var n_gen: usize = 0;
        for (0..cfg.max_new_tokens) |s| {
            const tok = try greedyArgmaxChecked(lg);
            if (isStopToken(tok, eos_opt, im_end_opt)) break;
            gen_toks[s] = tok;
            n_gen = s + 1;
            if (s + 1 < cfg.max_new_tokens) {
                lg = try sess.decodeStep(tok);
            }
        }
        const dec_ms = elapsedMs(t_d0);
        const decoded = try bpe.decode(allocator, gen_toks[0..n_gen]);
        texts[i] = decoded;
        t_init += 1;

        outcomes[i] = .{
            .trial_id = tr.trial_id,
            .prompt_sha256 = tr.prompt_sha256,
            .predicted_text = decoded,
            .prefill_ms = pref_ms,
            .decode_ms = dec_ms,
            .emitted_tokens = n_gen,
        };
    }

    return .{ .outcomes = outcomes, .texts = texts };
}

fn runCandidateNeedlesMetal(
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    gpu_w: *MetalPhotonWeights,
    bpe: *const model.BpeTokenizer,
    trials: []const NeedleTrialSpec,
    cfg: G3NeedleCliConfig,
    repr_kind: ReprAblationKind,
    fixed_trace_opt: ?[]const []const u32,
    record_trace_out: ?[][]u32,
    is_last_suite: bool,
) !struct { outcomes: []CandidateTrialOutcome, texts: [][]u8, selected_bufs: [][]u32 } {
    var max_p: usize = 0;
    for (trials) |t| max_p = @max(max_p, t.prompt_tokens.len);
    const max_ctx = @max(cfg.max_context_tokens, max_p + cfg.max_new_tokens + 64);

    const eff_k: u32 = if (repr_kind == .summary_only) 0 else cfg.recall_k;
    const eff_router: generation.SparseRouterMode = if (fixed_trace_opt != null and eff_k > 0)
        .fixed_trace
    else
        cfg.router_mode;
    const eff_repr = repr_kind.toRecallReprMode();

    const eos_opt = bpe.eosId();
    const im_end_opt = findAddedTokenId(bpe, "<|im_end|>");

    var sess = try MetalSession.init(allocator, device, photon_kernels, gpu_w, .{
        .mode = .rec_gen,
        .max_context_tokens = max_ctx,
        .eos_token_id = im_end_opt orelse eos_opt,
        .sampling = .{ .mode = .greedy },
        .sparse_recall_top_k_override = eff_k,
        .one_softmax_bg_mode = cfg.bg_mode,
        .bg_log_w_bias = cfg.bg_log_w_bias,
        .sparse_router_mode = eff_router,
        .router_seed = cfg.seed,
        .router_refresh_interval = cfg.router_refresh_interval,
        .router_inv_temp = cfg.router_inv_temp,
        .router_hybrid_alpha = cfg.router_hybrid_alpha,
        .router_min_layer_frac = cfg.router_min_layer_frac,
        .use_fused_hint8_decode = cfg.use_fused_hint8_decode,
        .recall_repr_mode = eff_repr,
        .recall_halo_blocks = cfg.recall_halo_blocks,
        .recall_kv_cache_cap_mib = cfg.recall_kv_cache_cap_mib,
        .bg_adaptive_top_m = cfg.bg_adaptive_top_m,
        .phase5_prefill_mode = cfg.p5_prefill_mode,
        .prefill_group_q = cfg.p5_group_q,
        .local_swa_window_override = cfg.p5_swa_w,
        .p5_pin_sink_blocks = cfg.p5_pin_sink_blocks,
        .p5_router_mode = if (fixed_trace_opt != null or eff_k == 0) .legacy else cfg.p5_router_mode,
        .p5_cache_policy = cfg.p5_cache_policy,
        .compressed_kv_miss_policy = cfg.p5_miss_policy,
        .p5_max_visited_nodes = cfg.p5_max_visits,
        .p5_adaptive_k_min = cfg.p5_adaptive_k_min,
        .p5_adaptive_k_max = cfg.p5_adaptive_k_max,
        .p5_adaptive_mass_thresh = cfg.p5_adaptive_mass_thresh,
        .p5_query_pool_len = cfg.p5_query_pool_len,
        .p5_max_bg_nodes = cfg.p5_max_bg_nodes,
        .p6_router_subblock_count = cfg.p6_router_subblock_count,
        .p6_router_shortlist_alpha = cfg.p6_router_shortlist_alpha,
        .p6_router_submodular_tau = cfg.p6_router_submodular_tau,
        .p6_router_adaptive_cov_thresh = cfg.p6_router_adaptive_cov_thresh,
        .p6_router_k_min = cfg.p6_router_k_min,
        .p6_router_evicted_slack_bias = cfg.p6_router_evicted_slack_bias,
        .p6_causal_turn_trigger_tokens = cfg.p6_causal_turn_trigger_tokens,
        .p6_router_sticky_gamma = cfg.p6_router_sticky_gamma,
        .p6_router_sticky_beta = cfg.p6_router_sticky_beta,
        .p6_router_xlayer_alpha = cfg.p6_router_xlayer_alpha,
        .p6_prefill_route_q = cfg.p6_prefill_route_q,
        .p6_shortlist_resident_backfill = cfg.p6_shortlist_resident_backfill,
        .p6_norm_resident_only = cfg.p6_norm_resident_only,
        .p6_sticky_resident_only = cfg.p6_sticky_resident_only,
        .p6_retention_policy = cfg.p6_retention_policy,
        .p7_sdpa_opt_stage = cfg.p7_sdpa_opt_stage,
        .p7_profile_prefill_stages = cfg.p7_profile_prefill_stages,
        .p7_fast_prefill = cfg.p7_fast_prefill,
        .p6_bg_expand_budget = cfg.p6_bg_expand_budget,
        .p6_decode_router_refresh = cfg.p6_decode_router_refresh,
    });
    defer sess.deinit();

    const outcomes = try allocator.alloc(CandidateTrialOutcome, trials.len);
    errdefer allocator.free(outcomes);
    const texts = try allocator.alloc([]u8, trials.len);
    var t_init: usize = 0;
    errdefer {
        for (texts[0..t_init]) |s| allocator.free(s);
        allocator.free(texts);
    }
    const sel_bufs = try allocator.alloc([]u32, trials.len);
    var s_init: usize = 0;
    errdefer {
        for (sel_bufs[0..s_init]) |s| allocator.free(s);
        allocator.free(sel_bufs);
    }

    const gen_toks = try allocator.alloc(u32, cfg.max_new_tokens);
    defer allocator.free(gen_toks);

    for (trials, 0..) |tr, i| {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);

        // Zero oracle answer text or oracle target blocks ever passed to candidate!
        sess.config.oracle_target_blocks = &.{};
        if (fixed_trace_opt) |ft| {
            sess.config.fixed_recall_blocks = ft[i];
        } else {
            sess.config.fixed_recall_blocks = &.{};
        }

        sess.gpu_stats.reset();

        const t_p0 = nowNs();
        try sess.prefill(tr.prompt_tokens);
        const pref_ms = elapsedMs(t_p0);
        if (is_last_suite and i + 1 == trials.len and (cfg.release_lower_enc_weights or trials.len == 1)) {
            _ = sess.releaseLowerEncodersAndWeights(gpu_w);
        } else {
            _ = sess.releaseLowerEncoders();
        }

        // Capture candidate's actual selected block IDs S (<= K).
        const active_sel = sess.activeRecallBlocks();
        sel_bufs[i] = try allocator.dupe(u32, active_sel);
        s_init += 1;
        if (record_trace_out) |rt| {
            rt[i] = try allocator.dupe(u32, active_sel);
        }

        // Strict decode-only lower-encoder counter check (starts after prefill & release).
        const low_before_dec = sess.gpu_stats.lower_encoder_decode_dispatches;

        const t_d0 = nowNs();
        var n_gen: usize = 0;
        for (0..cfg.max_new_tokens) |s| {
            const lg = try sess.nextLogits();
            const tok = try greedyArgmaxChecked(lg);
            if (isStopToken(tok, eos_opt, im_end_opt)) break;
            gen_toks[s] = tok;
            n_gen = s + 1;
            if (s + 1 < cfg.max_new_tokens) {
                _ = try sess.stepForcedToken(tok);
            }
        }
        const dec_ms = elapsedMs(t_d0);

        const decoded = try bpe.decode(allocator, gen_toks[0..n_gen]);
        texts[i] = decoded;
        t_init += 1;

        outcomes[i] = .{
            .trial_id = tr.trial_id,
            .prompt_sha256 = tr.prompt_sha256,
            .predicted_text = decoded,
            .selected_blocks = sel_bufs[i],
            .ckv_hits = sess.gpu_stats.compressed_kv_hits,
            .ckv_misses = sess.gpu_stats.compressed_kv_misses,
            .ckv_bg_demoted_misses = sess.gpu_stats.compressed_kv_bg_demoted_misses,
            .ckv_evictions = sess.gpu_stats.compressed_kv_evictions,
            .ckv_fallback_blocks = sess.gpu_stats.compressed_kv_fallback_blocks,
            .recall_blocks_materialized = sess.gpu_stats.recall_blocks_materialized,
            .recall_blocks_reused = sess.gpu_stats.recall_blocks_reused,
            .lower_enc_decode_dispatches = sess.gpu_stats.lower_encoder_decode_dispatches -| low_before_dec,
            .prefill_ms = pref_ms,
            .decode_ms = dec_ms,
            .emitted_tokens = n_gen,
        };
    }

    return .{ .outcomes = outcomes, .texts = texts, .selected_bufs = sel_bufs };
}

/// CLI entrypoint for `--phase5-mode g3_needles` (P5-G3.3 Needle & Historical Retrieval Harness).
pub fn runG3NeedlesCli(
    allocator: std.mem.Allocator,
    io: Io,
    cfg_in: G3NeedleCliConfig,
    out: *Io.Writer,
) !void {
    if (cfg_in.native_hint8_rfrt_path == null and cfg_in.photon_rfrt_path == null) {
        return error.NoModelConfigured;
    }

    // Peek PHOTON RFRT header config up front (without uploading GPU weights!) so `W` and `B`
    // match the actual checkpoint's `local_swa_window` and `metaContextSize()` before generating
    // needle trials or verifying the promotion lock!
    var cfg = cfg_in;
    if (cfg.photon_rfrt_path) |ppath| {
        var hdr_file = try Io.Dir.cwd().openFile(io, ppath, .{ .mode = .read_only });
        defer hdr_file.close(io);
        const hdr_stat = try hdr_file.stat(io);
        const hdr_map = try std.posix.mmap(null, @intCast(hdr_stat.size), .{ .READ = true }, .{ .TYPE = .SHARED }, hdr_file.handle, 0);
        defer std.posix.munmap(hdr_map);
        var hdr_reader = try model.CheckpointReader.openBorrowed(allocator, hdr_map);
        defer hdr_reader.deinit();
        const ckpt_meta = hdr_reader.validated.meta;
        var ckpt_blk_u64: u64 = 1;
        const n_lvls: usize = @min(@as(usize, ckpt_meta.num_levels), model.schema.MAX_LEVELS);
        for (0..n_lvls) |lvl| {
            ckpt_blk_u64 = std.math.mul(u64, ckpt_blk_u64, ckpt_meta.levels[lvl].chunk_size) catch return error.InvalidBlockSize;
        }
        const ckpt_blk: u32 = std.math.cast(u32, ckpt_blk_u64) orelse return error.InvalidBlockSize;
        const resolved = try resolveCheckpointWindowAndBlock(
            cfg.swa_window,
            cfg.swa_window_explicit,
            cfg.block_size,
            cfg.block_size_explicit,
            ckpt_meta.local_swa_window,
            ckpt_blk,
        );
        cfg.swa_window = resolved.swa_window;
        if (cfg.p5_swa_w) |w_ov| {
            if (w_ov > cfg.swa_window) cfg.swa_window = w_ov;
        }
        cfg.block_size = resolved.block_size;
    }

    const assets = try phase5_corpus.hashQwen38TokenizerAssets(allocator, io, cfg.hf_dir);
    const lock_sha_opt = try validateG3RunPolicy(allocator, io, cfg, assets);

    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{cfg.hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();

    // Optionally load local haystack texts from a Phase V dev/confirm manifest.
    var haystack_texts: std.ArrayList([]u8) = .empty;
    defer {
        for (haystack_texts.items) |s| allocator.free(s);
        haystack_texts.deinit(allocator);
    }
    var haystack_groups: std.ArrayList([]u8) = .empty;
    defer {
        for (haystack_groups.items) |s| allocator.free(s);
        haystack_groups.deinit(allocator);
    }

    if (cfg.haystack_manifest_path) |mpath| {
        if (cfg.partition == .confirmation) {
            const lock_path = cfg.promotion_lock_path orelse return error.ConfirmationRequiresPromotionLock;
            var lock = try phase5_lock.loadAndVerifyPromotionLockFile(allocator, io, lock_path);
            defer lock.deinit();
            const bound = lock.findSuite(cfg.haystack_suite_name) orelse return error.SuiteNotBoundInLock;
            const ticket = phase5_lock.VerifiedConfirmationTicket{
                .lock_canonical_sha256 = lock.canonical_sha256,
                .confirm_manifest_sha256 = lock.spec.confirm_manifest_sha256,
                .suite_name = bound.suite_name,
                .window_count = bound.window_count,
                .role_mask_sha256 = bound.role_mask_sha256,
                .combined_window_sha256 = bound.combined_window_sha256,
                .combined_prompt_sha256 = bound.combined_prompt_sha256,
                .combined_target_sha256 = bound.combined_target_sha256,
                .run_id = cfg.run_id,
            };
            var suite = try phase5_corpus.loadPhase5EvalSuite(
                allocator,
                io,
                mpath,
                cfg.haystack_suite_name,
                assets,
                .confirmation_eval,
                &ticket,
            );
            defer suite.deinit();
            for (suite.windows) |w| {
                const dec = try bpe.decode(allocator, w.tokens[0..@min(w.tokens.len, 1024)]);
                try haystack_texts.append(allocator, dec);
                try haystack_groups.append(allocator, try allocator.dupe(u8, w.window_id));
            }
        } else {
            var suite = try phase5_corpus.loadPhase5EvalSuite(
                allocator,
                io,
                mpath,
                cfg.haystack_suite_name,
                assets,
                .dev_tuning,
                null,
            );
            defer suite.deinit();
            for (suite.windows) |w| {
                const dec = try bpe.decode(allocator, w.tokens[0..@min(w.tokens.len, 1024)]);
                try haystack_texts.append(allocator, dec);
                try haystack_groups.append(allocator, try allocator.dupe(u8, w.window_id));
            }
        }
    }

    const ht_const = try allocator.alloc([]const u8, haystack_texts.items.len);
    defer allocator.free(ht_const);
    for (haystack_texts.items, 0..) |s, i| ht_const[i] = s;
    const hg_const = try allocator.alloc([]const u8, haystack_groups.items.len);
    defer allocator.free(hg_const);
    for (haystack_groups.items, 0..) |s, i| hg_const[i] = s;

    var trial_set = try buildNeedleTrialSet(allocator, &bpe, .{
        .n_trials = cfg.n_trials,
        .target_prompt_tokens = cfg.target_prompt_tokens,
        .swa_window = cfg.swa_window,
        .block_size = cfg.block_size,
        .seed = cfg.seed,
        .partition = cfg.partition,
        .haystack_texts = ht_const,
        .haystack_group_ids = hg_const,
    });
    defer trial_set.deinit();

    var ts_buf: [32]u8 = undefined;
    const utc = utcNowIso8601(&ts_buf);

    try out.print(
        "\n=== REFRACT Phase V P5-G3.3 Needle & Historical Retrieval Harness | run_id={s} | part={s} | trials={d} | prompt_len={d} | W={d} B={d} K={d} | load_drafter=false ===\n",
        .{ cfg.run_id, @tagName(cfg.partition), trial_set.trials.len, cfg.target_prompt_tokens, cfg.swa_window, cfg.block_size, cfg.recall_k },
    );
    try out.flush();

    var device = try Device.initDefault();
    defer device.deinit();
    var photon_kernels = try PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var nat_outcomes_opt: ?[]NativeTrialOutcome = null;
    var nat_texts_opt: ?[][]u8 = null;
    defer {
        if (nat_outcomes_opt) |o| allocator.free(o);
        if (nat_texts_opt) |ts| {
            for (ts) |s| allocator.free(s);
            allocator.free(ts);
        }
    }

    if (cfg.native_hint8_rfrt_path) |npath| {
        const nr = try runNativeNeedlesMetal(allocator, io, &device, &photon_kernels, npath, &bpe, trial_set.trials, cfg);
        nat_outcomes_opt = nr.outcomes;
        nat_texts_opt = nr.texts;
        var n_pass: usize = 0;
        for (trial_set.trials, nr.outcomes) |tr, no| {
            if (try scoreExactNormalizedAnswer(allocator, no.predicted_text, tr.expected_answer)) n_pass += 1;
        }
        const nw = try phase5_stats.wilson95Ci(n_pass, trial_set.trials.len);
        try out.print(
            "  [Native 27B] exact_ans={d}/{d} ({d:.1}%, Wilson 95% CI=[{d:.1}%, {d:.1}%])\n",
            .{ n_pass, trial_set.trials.len, nw.rate * 100.0, nw.ci95_lo * 100.0, nw.ci95_hi * 100.0 },
        );
        try out.flush();
    }

    const ppath = cfg.photon_rfrt_path orelse return;
    var file = try Io.Dir.cwd().openFile(io, ppath, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const raw_map = try std.posix.mmap(null, @intCast(stat.size), .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
    defer std.posix.munmap(raw_map);

    var reader = try model.CheckpointReader.openBorrowed(allocator, raw_map);
    defer reader.deinit();
    var gpu_w = try MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &reader, .{ .storage_mode = .shared });
    defer gpu_w.deinit();

    var repr_list: [4]ReprAblationKind = undefined;
    var n_reprs: usize = 0;
    switch (cfg.repr_ablation) {
        .single_op => {
            repr_list[0] = switch (cfg.recall_repr_mode) {
                .compressed_kv_int8 => .int8_cached,
                .exact_kv_oracle, .dense_exact_kv_oracle => .exact_kv,
                .stateless_halo => .stateless_halo,
            };
            n_reprs = 1;
        },
        .all_controlled => {
            repr_list[0] = .int8_cached;
            repr_list[1] = .exact_kv;
            repr_list[2] = .summary_only;
            n_reprs = 3;
        },
        .exact_kv => {
            repr_list[0] = .exact_kv;
            n_reprs = 1;
        },
        .int8_cached => {
            repr_list[0] = .int8_cached;
            n_reprs = 1;
        },
        .summary_only => {
            repr_list[0] = .summary_only;
            n_reprs = 1;
        },
    }

    var saved_trace: ?[][]u32 = null;
    defer if (saved_trace) |st| {
        for (st) |sl| allocator.free(sl);
        allocator.free(st);
    };

    for (repr_list[0..n_reprs], 0..) |rk, ri| {
        const use_fixed = (ri > 0 and cfg.controlled_route_trace and saved_trace != null and rk != .summary_only);
        const should_record = (ri == 0 and n_reprs > 1 and cfg.controlled_route_trace and rk != .summary_only);
        if (should_record) {
            saved_trace = try allocator.alloc([]u32, trial_set.trials.len);
            for (saved_trace.?) |*sl| sl.* = &.{};
        }

        var fixed_const_opt: ?[][]const u32 = null;
        defer if (fixed_const_opt) |fc| allocator.free(fc);
        if (use_fixed) {
            const fc = try allocator.alloc([]const u32, saved_trace.?.len);
            for (saved_trace.?, 0..) |sl, idx| fc[idx] = sl;
            fixed_const_opt = fc;
        }

        const cand_run = try runCandidateNeedlesMetal(
            allocator,
            &device,
            &photon_kernels,
            &gpu_w,
            &bpe,
            trial_set.trials,
            cfg,
            rk,
            if (fixed_const_opt) |fc| fc else null,
            if (should_record) saved_trace.? else null,
            ri + 1 == n_reprs,
        );
        defer {
            allocator.free(cand_run.outcomes);
            for (cand_run.texts) |s| allocator.free(s);
            allocator.free(cand_run.texts);
            for (cand_run.selected_bufs) |s| allocator.free(s);
            allocator.free(cand_run.selected_bufs);
        }

        var eff_thresh = cfg.thresholds;
        if (cfg.partition == .confirmation) eff_thresh.fail_on_underpowered = true;

        const report = try evaluateNeedleOutcomes(
            allocator,
            trial_set.trials,
            cand_run.outcomes,
            nat_outcomes_opt,
            eff_thresh,
            .{
                .replicates = cfg.bootstrap_replicates,
                .seed = cfg.seed,
            },
        );

        try out.print(
            "  [{s}:{s}{s}] RecBlk@K={d:.1}% [95%CI {d:.1}..{d:.1}%] | AllReq={d:.1}% | Ans={d:.1}% (Wilson {d:.1}..{d:.1}%) | ckv={d}/{d} evict={d} | low_enc={d} | {s}\n",
            .{
                cfg.model_label,
                rk.name(),
                if (use_fixed) ":fixed_trace" else "",
                report.retrieval.mean_rec_blk_at_k * 100.0,
                report.retrieval.rec_blk_ci95_lo * 100.0,
                report.retrieval.rec_blk_ci95_hi * 100.0,
                report.retrieval.all_required_exact_rate * 100.0,
                report.cand_answer.rate * 100.0,
                report.cand_answer.wilson_95.ci95_lo * 100.0,
                report.cand_answer.wilson_95.ci95_hi * 100.0,
                report.cache.ckv_hits,
                report.cache.ckv_hits + report.cache.ckv_misses,
                report.cache.ckv_evictions,
                report.cache.lower_enc_decode_dispatches,
                if (report.gate.overall_passed) "PASS" else "FAIL",
            },
        );
        if (report.paired_answer) |pr| {
            try out.print(
                "    paired C-N={d:.2}pp [95%CI {d:.2}..{d:.2}pp, 1-sided lo={d:.2}pp] | cand_only={d} native_only={d}\n",
                .{ pr.diff_pp, pr.ci95_lo_pp, pr.ci95_hi_pp, pr.one_sided_95_lo_pp, pr.n_cand_only, pr.n_native_only },
            );
        }

        const rec_run_id = if (n_reprs > 1)
            try std.fmt.allocPrint(allocator, "{s}_{s}", .{ cfg.run_id, rk.name() })
        else
            try allocator.dupe(u8, cfg.run_id);
        defer allocator.free(rec_run_id);

        const rec_line = try formatRetrievalLedgerRecord(
            allocator,
            rec_run_id,
            utc,
            cfg.model_label,
            cfg.partition,
            rk.name(),
            use_fixed,
            cfg.target_prompt_tokens,
            cfg.swa_window,
            cfg.block_size,
            if (rk == .summary_only) 0 else cfg.recall_k,
            if (use_fixed) .fixed_trace else cfg.router_mode,
            cfg.bg_mode,
            cfg.seed,
            trial_set.haystack_source_sha256,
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
    }

    try out.flush();
}
