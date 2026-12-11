const std = @import("std");
const tokenizer_mod = @import("../model/tokenizer.zig");

/// Sentinel separating archived cross-turn token spans so suffix matches never bridge turns.
pub const SENTINEL_TOKEN: u32 = std.math.maxInt(u32);
pub const MAX_SUFFIX_DRAFT: usize = 32;
pub const WARM_CURSOR_SCORE_BONUS: usize = 16;
const NONE_INDEX: u32 = std.math.maxInt(u32);

pub const SuffixError = error{
    InvalidConfig,
} || std.mem.Allocator.Error;

pub const MatchSource = enum {
    none,
    current_turn,
    cross_turn,
};

pub const SuffixConfig = struct {
    /// Minimum exact trailing n-gram length required to trigger a lookup.
    min_match: usize = 3,
    /// Maximum backward extension length checked per candidate match.
    max_match: usize = 64,
    /// Minimum continuation tokens required to accept a suffix proposal instead of deferring.
    min_draft: usize = 2,
    /// Maximum continuation tokens emitted in a single suffix proposal (`8..16` recommended).
    max_draft: usize = 12,
    /// Maximum prior occurrences scanned along the hash chain (strictly bounds worst-case latency).
    max_candidates: usize = 64,
    /// Minimum calibrated confidence in `[0, 1]` required to fire instead of deferring.
    min_confidence: f32 = 0.55,
    /// Rolling acceptance-rate floor below which `effective_min_match` tightens adaptively.
    min_hit_rate: f32 = 0.25,
    /// EMA smoothing factor for acceptance-rate tracking.
    ema_alpha: f32 = 0.20,
    /// Multiplier mapping matched suffix length to adaptive draft length.
    draft_length_multiplier: f32 = 2.0,
    /// Keep recent prior turns (separated by `SENTINEL_TOKEN`) for cross-turn RAG/tool loops.
    enable_cross_turn: bool = true,
    /// Maximum total tokens retained across archived turns + current turn before compaction.
    max_total_tokens: usize = 65_536,

    pub fn validate(self: SuffixConfig) SuffixError!void {
        if (self.min_match == 0 or self.min_match > self.max_match) return error.InvalidConfig;
        if (self.min_draft == 0 or self.max_draft == 0 or self.min_draft > self.max_draft) return error.InvalidConfig;
        if (self.max_draft > MAX_SUFFIX_DRAFT) return error.InvalidConfig;
        if (self.max_candidates == 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.min_confidence) or self.min_confidence < 0.0 or self.min_confidence > 1.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.min_hit_rate) or self.min_hit_rate < 0.0 or self.min_hit_rate > 1.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.ema_alpha) or self.ema_alpha <= 0.0 or self.ema_alpha > 1.0) {
            return error.InvalidConfig;
        }
        if (!std.math.isFinite(self.draft_length_multiplier) or self.draft_length_multiplier <= 0.0) {
            return error.InvalidConfig;
        }
        if (self.max_total_tokens < 64) return error.InvalidConfig;
    }
};

pub const SuffixProposal = struct {
    tokens: [MAX_SUFFIX_DRAFT]u32 = @splat(0),
    len: usize = 0,
    match_len: usize = 0,
    match_count: usize = 0,
    confidence: f32 = 0.0,
    source: MatchSource = .none,
    warm_cursor_hit: bool = false,
    query_ns: u64 = 0,

    pub fn slice(self: *const SuffixProposal) []const u32 {
        return self.tokens[0..self.len];
    }

    pub fn shouldUse(self: *const SuffixProposal) bool {
        return self.len > 0;
    }
};

pub const SuffixStats = struct {
    queries: usize = 0,
    hits: usize = 0,
    defers: usize = 0,
    tokens_proposed: usize = 0,
    tokens_accepted: usize = 0,
    total_query_ns: u64 = 0,
    ema_accept_rate: f32 = 0.75,
    consecutive_zero_accepts: usize = 0,

    pub fn hitRate(self: SuffixStats) f64 {
        if (self.queries == 0) return 0.0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(self.queries));
    }

    pub fn acceptanceRate(self: SuffixStats) f64 {
        if (self.tokens_proposed == 0) return 0.0;
        return @as(f64, @floatFromInt(self.tokens_accepted)) / @as(f64, @floatFromInt(self.tokens_proposed));
    }

    pub fn meanQueryUs(self: SuffixStats) f64 {
        if (self.queries == 0) return 0.0;
        return (@as(f64, @floatFromInt(self.total_query_ns)) / 1_000.0) /
            @as(f64, @floatFromInt(self.queries));
    }
};

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.UPTIME_RAW, &ts) != 0) return 0;
    const sec: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const nsec: u64 = if (ts.nsec > 0) @intCast(ts.nsec) else 0;
    return sec * 1_000_000_000 + nsec;
}

inline fn mix64(x_in: u64) u64 {
    var x = x_in;
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    return x;
}

fn hashNgramEndingAt(tokens: []const u32, end_idx: usize, n: usize) ?u64 {
    if (end_idx + 1 < n) return null;
    const start = end_idx + 1 - n;
    var h: u64 = 0x9e3779b97f4a7c15 ^ @as(u64, @intCast(n));
    for (tokens[start .. end_idx + 1]) |tok| {
        if (tok == SENTINEL_TOKEN) return null;
        h = mix64(h ^ @as(u64, tok) ^ (h << 7) ^ (h >> 3));
    }
    return h;
}

/// Zero-weight, Metal-free Adaptive SuffixDecoding / PLD+ speculative drafter.
///
/// Maintains an O(1)-insert hash-chained suffix index over the current turn (prompt + generated)
/// plus an optional cross-turn recent corpus separated by `SENTINEL_TOKEN`. Queries execute in
/// bounded O(max_candidates) time (`< 0.05 ms` typical, `< 0.2 ms` worst-case) and apply adaptive
/// match-length and confidence/hit-rate gating so strong prompt/code/JSON/RAG/tool repetitions
/// fire immediately while novel text cleanly defers to a neural drafter (`DFlash-2` / `MTP`).
pub const AdaptiveSuffixDrafter = struct {
    allocator: std.mem.Allocator,
    config: SuffixConfig,
    tokens: std.ArrayList(u32) = .empty,
    prev: std.ArrayList(u32) = .empty,
    head: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    turn_start: usize = 0,
    last_proposed_pos: ?usize = null,
    warm_cursor_pos: ?usize = null,
    stats: SuffixStats = .{},

    pub fn init(allocator: std.mem.Allocator, config: SuffixConfig) SuffixError!AdaptiveSuffixDrafter {
        try config.validate();
        return .{
            .allocator = allocator,
            .config = config,
        };
    }

    pub fn deinit(self: *AdaptiveSuffixDrafter) void {
        self.head.deinit(self.allocator);
        self.prev.deinit(self.allocator);
        self.tokens.deinit(self.allocator);
    }

    /// Clears both the current turn and any archived cross-turn corpus plus statistics.
    pub fn resetAll(self: *AdaptiveSuffixDrafter) void {
        self.tokens.clearRetainingCapacity();
        self.prev.clearRetainingCapacity();
        self.head.clearRetainingCapacity();
        self.turn_start = 0;
        self.last_proposed_pos = null;
        self.warm_cursor_pos = null;
        self.stats = .{};
    }

    /// Begins a new generation turn. When `config.enable_cross_turn` is true, retains the previous
    /// turn in the suffix index separated by `SENTINEL_TOKEN` (compacting if capacity is exceeded);
    /// otherwise clears the current turn cleanly.
    pub fn startNewTurn(self: *AdaptiveSuffixDrafter) SuffixError!void {
        self.last_proposed_pos = null;
        self.warm_cursor_pos = null;
        if (!self.config.enable_cross_turn) {
            self.truncateCurrentTurn(0);
            self.stats.consecutive_zero_accepts = 0;
            return;
        }
        if (self.tokens.items.len > self.turn_start) {
            try self.appendRawToken(SENTINEL_TOKEN);
            self.turn_start = self.tokens.items.len;
        }
        if (self.tokens.items.len > self.config.max_total_tokens) {
            try self.compactArchive();
        }
        self.stats.consecutive_zero_accepts = 0;
    }

    pub fn currentTurnLen(self: *const AdaptiveSuffixDrafter) usize {
        return self.tokens.items.len - self.turn_start;
    }

    pub fn totalIndexedTokens(self: *const AdaptiveSuffixDrafter) usize {
        return self.tokens.items.len;
    }

    /// O(1) append of one committed token (prompt or generated) to the suffix index.
    pub fn appendToken(self: *AdaptiveSuffixDrafter, token: u32) SuffixError!void {
        if (token == SENTINEL_TOKEN) return;
        try self.appendRawToken(token);
    }

    /// O(N) append of a slice of committed tokens (e.g. prompt or accepted draft span).
    pub fn appendTokens(self: *AdaptiveSuffixDrafter, toks: []const u32) SuffixError!void {
        if (toks.len == 0) return;
        try self.tokens.ensureUnusedCapacity(self.allocator, toks.len);
        try self.prev.ensureUnusedCapacity(self.allocator, toks.len);
        for (toks) |tok| {
            if (tok == SENTINEL_TOKEN) continue;
            try self.appendRawToken(tok);
        }
    }

    /// Exact O(removed) rollback of the current turn to `new_turn_len` tokens.
    pub fn truncateCurrentTurn(self: *AdaptiveSuffixDrafter, new_turn_len: usize) void {
        if (new_turn_len >= self.currentTurnLen()) return;
        const target_total = self.turn_start + new_turn_len;

        while (self.tokens.items.len > target_total) {
            const idx = self.tokens.items.len - 1;
            const prev_idx = self.prev.items[idx];
            if (hashNgramEndingAt(self.tokens.items, idx, self.config.min_match)) |h| {
                if (self.head.get(h)) |cur_head| {
                    if (cur_head == @as(u32, @intCast(idx))) {
                        if (prev_idx == NONE_INDEX) {
                            _ = self.head.remove(h);
                        } else {
                            self.head.putAssumeCapacity(h, prev_idx);
                        }
                    }
                }
            }
            _ = self.tokens.pop();
            _ = self.prev.pop();
        }
        if (self.last_proposed_pos) |lp| {
            if (lp >= target_total) self.last_proposed_pos = null;
        }
        if (self.warm_cursor_pos) |wp| {
            if (wp >= target_total) self.warm_cursor_pos = null;
        }
    }

    /// Indexes an auxiliary shadow token sequence (e.g., unified-diff `+`/` ` prefixed lines
    /// or JSON-escaped string view) into the archived suffix corpus separated by `SENTINEL_TOKEN`
    /// without disturbing the active turn's trailing tokens.
    pub fn indexShadowTokens(self: *AdaptiveSuffixDrafter, shadow_toks: []const u32) SuffixError!void {
        if (shadow_toks.len == 0) return;

        var saved_turn: []u32 = &.{};
        defer if (saved_turn.len > 0) self.allocator.free(saved_turn);
        if (self.currentTurnLen() > 0) {
            saved_turn = try self.allocator.dupe(u32, self.tokens.items[self.turn_start..]);
            self.truncateCurrentTurn(0);
        }

        if (self.tokens.items.len > 0 and self.tokens.items[self.tokens.items.len - 1] != SENTINEL_TOKEN) {
            try self.appendRawToken(SENTINEL_TOKEN);
        }
        try self.tokens.ensureUnusedCapacity(self.allocator, shadow_toks.len + 1);
        try self.prev.ensureUnusedCapacity(self.allocator, shadow_toks.len + 1);
        for (shadow_toks) |tok| {
            if (tok == SENTINEL_TOKEN) continue;
            try self.appendRawToken(tok);
        }
        try self.appendRawToken(SENTINEL_TOKEN);
        self.turn_start = self.tokens.items.len;
        self.last_proposed_pos = null;
        self.warm_cursor_pos = null;

        if (self.tokens.items.len > self.config.max_total_tokens) {
            try self.compactArchive();
        }
        if (saved_turn.len > 0) {
            try self.appendTokens(saved_turn);
        }
    }

    /// Indexes both `+`-prefixed and space-prefixed unified-diff shadow views of `text` so
    /// code-edit and patch turns match raw file blocks from earlier context.
    pub fn indexShadowDiffLines(
        self: *AdaptiveSuffixDrafter,
        tok: *const tokenizer_mod.Tokenizer,
        text: []const u8,
    ) (SuffixError || tokenizer_mod.TokenizerError)!void {
        if (text.len == 0) return;
        inline for ([_]u8{ '+', ' ' }) |prefix| {
            const view = try buildShadowDiffLines(self.allocator, text, prefix);
            defer self.allocator.free(view);
            const ids = try tok.encodeNoSpecial(self.allocator, view);
            defer self.allocator.free(ids);
            try self.indexShadowTokens(ids);
        }
    }

    /// Indexes a JSON-string-escaped shadow view of `text` so tool-call file payloads
    /// (`write_file` / `edit_file`) match raw source blocks from the prompt.
    pub fn indexShadowJsonEscaped(
        self: *AdaptiveSuffixDrafter,
        tok: *const tokenizer_mod.Tokenizer,
        text: []const u8,
    ) (SuffixError || tokenizer_mod.TokenizerError)!void {
        if (text.len == 0) return;
        const escaped = try buildShadowJsonEscaped(self.allocator, text);
        defer self.allocator.free(escaped);
        const ids = try tok.encodeNoSpecial(self.allocator, escaped);
        defer self.allocator.free(ids);
        try self.indexShadowTokens(ids);
    }

    /// Records the verification outcome of a suffix proposal to adapt gating, draft length,
    /// and warm-cursor continuation tracking.
    pub fn recordOutcome(self: *AdaptiveSuffixDrafter, proposed: usize, accepted: usize) void {
        if (proposed == 0) return;
        const clamped_acc: usize = @min(accepted, proposed);
        self.stats.tokens_proposed += proposed;
        self.stats.tokens_accepted += clamped_acc;

        const step_rate: f32 = @as(f32, @floatFromInt(clamped_acc)) / @as(f32, @floatFromInt(proposed));
        const a = self.config.ema_alpha;
        self.stats.ema_accept_rate = (1.0 - a) * self.stats.ema_accept_rate + a * step_rate;

        if (clamped_acc == 0) {
            self.stats.consecutive_zero_accepts += 1;
            self.warm_cursor_pos = null;
        } else {
            self.stats.consecutive_zero_accepts = 0;
            if (self.last_proposed_pos) |lp| {
                self.warm_cursor_pos = lp + clamped_acc;
            }
        }
    }

    /// Queries the suffix index for the current turn's trailing context.
    /// Returns a proposal with `len > 0` iff a high-confidence match passes adaptive gating;
    /// otherwise returns `len == 0` so callers cleanly defer to `DFlash-2` / `MTP`.
    pub fn propose(self: *AdaptiveSuffixDrafter, max_draft_override: ?usize) SuffixProposal {
        const t0 = monotonicNs();
        self.stats.queries += 1;
        self.last_proposed_pos = null;

        var out = SuffixProposal{};
        defer {
            const t1 = monotonicNs();
            out.query_ns = if (t1 >= t0) t1 - t0 else 0;
            self.stats.total_query_ns += out.query_ns;
            if (out.len > 0) {
                self.stats.hits += 1;
            } else {
                self.stats.defers += 1;
            }
        }

        const toks = self.tokens.items;
        const turn_len = self.currentTurnLen();
        if (turn_len < self.config.min_match) return out;

        const last_idx = toks.len - 1;
        const query_hash = hashNgramEndingAt(toks, last_idx, self.config.min_match) orelse return out;

        // Adaptive minimum match length tightens when rolling acceptance is poor or misses stack up.
        var extra_match: usize = 0;
        if (self.stats.ema_accept_rate < self.config.min_hit_rate) {
            extra_match += 1;
        }
        if (self.stats.consecutive_zero_accepts >= 2) {
            extra_match += @min(self.stats.consecutive_zero_accepts - 1, @as(usize, 3));
        }
        const effective_min_match: usize = @min(self.config.min_match + extra_match, self.config.max_match);

        var cand_idx = self.head.get(query_hash) orelse return out;
        // Skip the live tail entry itself (which sits at `head` right after `appendToken`).
        if (cand_idx == @as(u32, @intCast(last_idx))) {
            cand_idx = self.prev.items[last_idx];
        }

        var best_pos: usize = 0;
        var best_match_len: usize = 0;
        var best_score: usize = 0;
        var best_next_tok: u32 = SENTINEL_TOKEN;
        var best_is_current: bool = false;
        var best_is_warm: bool = false;
        var scanned: usize = 0;

        // Track up to 8 distinct candidate next-tokens to measure continuation consensus.
        var agree_toks: [8]u32 = @splat(SENTINEL_TOKEN);
        var agree_cnts: [8]usize = @splat(0);
        var agree_used: usize = 0;

        while (cand_idx != NONE_INDEX and scanned < self.config.max_candidates) : (scanned += 1) {
            const c: usize = cand_idx;
            cand_idx = self.prev.items[c];

            if (c >= last_idx) continue;
            if (c + 1 >= toks.len) continue;
            const next_tok = toks[c + 1];
            if (next_tok == SENTINEL_TOKEN) continue;

            // Verify exact n-gram equality to guard against hash collisions.
            if (!exactSuffixMatches(toks, last_idx, c, self.config.min_match)) continue;

            // Extend backwards up to `config.max_match` without crossing `SENTINEL_TOKEN` or turn start.
            const max_back_q: usize = last_idx - self.turn_start + 1;
            const max_back_c: usize = c + 1;
            const max_ext: usize = @min(self.config.max_match, @min(max_back_q, max_back_c));
            var mlen: usize = self.config.min_match;
            while (mlen < max_ext) : (mlen += 1) {
                const q_tok = toks[last_idx - mlen];
                const c_tok = toks[c - mlen];
                if (q_tok == SENTINEL_TOKEN or c_tok == SENTINEL_TOKEN or q_tok != c_tok) break;
            }

            if (mlen < effective_min_match) continue;

            // Record continuation consensus for the first predicted token.
            var found_slot = false;
            for (0..agree_used) |s| {
                if (agree_toks[s] == next_tok) {
                    agree_cnts[s] += 1;
                    found_slot = true;
                    break;
                }
            }
            if (!found_slot and agree_used < agree_toks.len) {
                agree_toks[agree_used] = next_tok;
                agree_cnts[agree_used] = 1;
                agree_used += 1;
            }

            // Prefer candidates continuing the warm cursor (+16 ranking bonus) and longer matches;
            // ties keep the most recent candidate (first visited).
            const is_warm = if (self.warm_cursor_pos) |wp| (c == wp or c == wp + 1) else false;
            const score: usize = mlen + (if (is_warm) WARM_CURSOR_SCORE_BONUS else 0);
            if (score > best_score) {
                best_score = score;
                best_match_len = mlen;
                best_pos = c;
                best_next_tok = next_tok;
                best_is_current = (c >= self.turn_start);
                best_is_warm = is_warm;
            }
        }

        if (best_match_len < effective_min_match) {
            self.last_proposed_pos = null;
            return out;
        }

        // Count how many qualifying candidates agreed with the best match's next token.
        var consensus: usize = 1;
        for (0..agree_used) |s| {
            if (agree_toks[s] == best_next_tok) {
                consensus = agree_cnts[s];
                break;
            }
        }

        // Calibrated confidence in [0, 1]: increases smoothly with match length and consensus,
        // modulated by rolling empirical acceptance rate.
        const excess: f32 = @floatFromInt(best_match_len - effective_min_match);
        var base_conf: f32 = 1.0 - 0.35 * @exp(-0.55 * excess);
        if (consensus > 1) {
            const bonus_steps: f32 = @floatFromInt(@min(consensus - 1, @as(usize, 4)));
            base_conf = @min(0.995, base_conf + 0.05 * bonus_steps);
        }
        const ema_clamped = std.math.clamp(self.stats.ema_accept_rate, 0.0, 1.0);
        const ema_factor: f32 = 0.40 + 0.60 * ema_clamped;
        const confidence = std.math.clamp(base_conf * ema_factor, 0.0, 1.0);

        if (confidence < self.config.min_confidence) return out;

        // Adaptive draft length scales with match length and acceptance rate.
        const cap_cfg: usize = if (max_draft_override) |ov|
            @min(ov, MAX_SUFFIX_DRAFT)
        else
            self.config.max_draft;
        const max_cap: usize = @min(cap_cfg, MAX_SUFFIX_DRAFT);
        if (max_cap < self.config.min_draft) return out;

        const max_cap_f: f32 = @floatFromInt(max_cap);
        const raw_target_f = std.math.clamp(
            @as(f32, @floatFromInt(best_match_len)) *
                self.config.draft_length_multiplier *
                (0.50 + 0.50 * ema_clamped),
            1.0,
            max_cap_f,
        );
        const raw_target: usize = @intFromFloat(@round(raw_target_f));
        const desired_len: usize = @max(self.config.min_draft, @min(max_cap, raw_target));

        // Gather continuation tokens starting at `best_pos + 1`.
        // For tight periodic loops (`stride = last_idx - best_pos`, `best_match_len >= stride`),
        // wrap periodically across the verified cycle so full blocks draft cleanly.
        const stride = last_idx - best_pos;
        const periodic = (best_is_current and stride >= 2 and best_match_len >= stride);

        var written: usize = 0;
        var cursor: usize = best_pos + 1;
        while (written < desired_len) {
            if (cursor >= toks.len) {
                if (periodic) {
                    cursor = best_pos + 1 + ((cursor - (best_pos + 1)) % stride);
                } else {
                    break;
                }
            }
            const t = toks[cursor];
            if (t == SENTINEL_TOKEN) break;
            out.tokens[written] = t;
            written += 1;
            cursor += 1;
        }

        if (written < self.config.min_draft) {
            out.len = 0;
            self.last_proposed_pos = null;
            return out;
        }

        self.last_proposed_pos = best_pos;
        out.len = written;
        out.match_len = best_match_len;
        out.match_count = consensus;
        out.confidence = confidence;
        out.source = if (best_is_current) .current_turn else .cross_turn;
        out.warm_cursor_hit = best_is_warm;
        return out;
    }

    fn appendRawToken(self: *AdaptiveSuffixDrafter, token: u32) SuffixError!void {
        // Pre-reserve both arrays before mutating `head` so an OOM cannot leave a dangling hash head.
        try self.tokens.ensureUnusedCapacity(self.allocator, 1);
        try self.prev.ensureUnusedCapacity(self.allocator, 1);
        const idx = self.tokens.items.len;
        self.tokens.appendAssumeCapacity(token);
        errdefer _ = self.tokens.pop();

        var prev_idx: u32 = NONE_INDEX;
        if (token != SENTINEL_TOKEN) {
            if (hashNgramEndingAt(self.tokens.items, idx, self.config.min_match)) |h| {
                const gop = try self.head.getOrPut(self.allocator, h);
                if (gop.found_existing) {
                    prev_idx = gop.value_ptr.*;
                }
                gop.value_ptr.* = @intCast(idx);
            }
        }
        self.prev.appendAssumeCapacity(prev_idx);
    }

    fn compactArchive(self: *AdaptiveSuffixDrafter) SuffixError!void {
        const keep_target: usize = self.config.max_total_tokens / 2;
        if (self.tokens.items.len <= keep_target) return;

        var drop = self.tokens.items.len - keep_target;
        // Never drop tokens belonging to the active turn.
        if (drop > self.turn_start) drop = self.turn_start;
        if (drop == 0) return;

        const kept_len = self.tokens.items.len - drop;
        std.mem.copyForwards(u32, self.tokens.items[0..kept_len], self.tokens.items[drop..]);
        self.tokens.shrinkRetainingCapacity(kept_len);
        self.turn_start -= drop;
        if (self.last_proposed_pos) |lp| {
            self.last_proposed_pos = if (lp >= drop) lp - drop else null;
        }
        if (self.warm_cursor_pos) |wp| {
            self.warm_cursor_pos = if (wp >= drop) wp - drop else null;
        }

        // Rebuild O(kept_len) hash chain cleanly.
        self.head.clearRetainingCapacity();
        self.prev.clearRetainingCapacity();
        try self.prev.ensureTotalCapacity(self.allocator, kept_len);
        for (0..kept_len) |idx| {
            var p: u32 = NONE_INDEX;
            if (self.tokens.items[idx] != SENTINEL_TOKEN) {
                if (hashNgramEndingAt(self.tokens.items, idx, self.config.min_match)) |h| {
                    const gop = try self.head.getOrPut(self.allocator, h);
                    if (gop.found_existing) {
                        p = gop.value_ptr.*;
                    }
                    gop.value_ptr.* = @intCast(idx);
                }
            }
            self.prev.appendAssumeCapacity(p);
        }
    }
};

/// Builds a unified-diff shadow text where every line is prefixed with `line_prefix` (e.g. `'+'` or `' '`).
pub fn buildShadowDiffLines(
    allocator: std.mem.Allocator,
    text: []const u8,
    line_prefix: u8,
) std.mem.Allocator.Error![]u8 {
    if (text.len == 0) return allocator.dupe(u8, "");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, text.len + text.len / 16 + 4);

    var line_start: usize = 0;
    while (line_start < text.len) {
        const nl = std.mem.indexOfScalarPos(u8, text, line_start, '\n');
        const line_end = if (nl) |p| p + 1 else text.len;
        try out.append(allocator, line_prefix);
        try out.appendSlice(allocator, text[line_start..line_end]);
        line_start = line_end;
    }
    return out.toOwnedSlice(allocator);
}

/// Builds a JSON-string-escaped shadow view of `text` (without enclosing quotes) for matching
/// code blocks emitted inside JSON tool-call string arguments.
pub fn buildShadowJsonEscaped(
    allocator: std.mem.Allocator,
    text: []const u8,
) std.mem.Allocator.Error![]u8 {
    if (text.len == 0) return allocator.dupe(u8, "");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, text.len + text.len / 8 + 8);

    const hex = "0123456789abcdef";
    for (text) |b| {
        switch (b) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\x08' => try out.appendSlice(allocator, "\\b"),
            '\x0c' => try out.appendSlice(allocator, "\\f"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => {
                const esc = [6]u8{ '\\', 'u', '0', '0', hex[(b >> 4) & 0x0f], hex[b & 0x0f] };
                try out.appendSlice(allocator, &esc);
            },
            else => try out.append(allocator, b),
        }
    }
    return out.toOwnedSlice(allocator);
}

fn exactSuffixMatches(tokens: []const u32, end_a: usize, end_b: usize, n: usize) bool {
    if (end_a + 1 < n or end_b + 1 < n) return false;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const ta = tokens[end_a - i];
        const tb = tokens[end_b - i];
        if (ta == SENTINEL_TOKEN or tb == SENTINEL_TOKEN or ta != tb) return false;
    }
    return true;
}
