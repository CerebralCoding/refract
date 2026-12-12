const std = @import("std");
const tokenizer_mod = @import("../model/tokenizer.zig");

/// Sentinel separating archived cross-turn token spans so suffix matches never bridge turns.
pub const SENTINEL_TOKEN: u32 = std.math.maxInt(u32);
pub const MAX_SUFFIX_DRAFT: usize = 32;
pub const WARM_CURSOR_SCORE_BONUS: usize = 16;

const NONE_INDEX: u32 = std.math.maxInt(u32);
const INLINE_EDGES: usize = 4;
const MAX_LINK_PROPAGATE: usize = 16;
const MAX_CONSENSUS_HOPS: usize = 32;

pub const SuffixError = error{
    InvalidConfig,
} || std.mem.Allocator.Error;

pub const MatchSource = enum {
    none,
    current_turn,
    cross_turn,
};

pub const SuffixConfig = struct {
    /// Minimum exact trailing suffix length required to trigger a lookup.
    min_match: usize = 3,
    /// Maximum matched suffix length considered for confidence and draft-length scaling.
    max_match: usize = 64,
    /// Minimum continuation tokens required to accept a suffix proposal instead of deferring.
    min_draft: usize = 2,
    /// Maximum continuation tokens emitted in a single suffix proposal (`7..16` recommended).
    max_draft: usize = 12,
    /// Retained for config compatibility (SAM resolves the exact longest suffix in O(1) without chain truncation).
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
    /// Maximum total tokens retained across archived turns + current turn before sliding compaction.
    max_total_tokens: usize = 131_072,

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

pub const SuffixMatchInfo = struct {
    match_len: usize = 0,
    endpos: ?usize = null,
    occ_count: usize = 0,
    consensus: usize = 0,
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

/// 64-byte cache-friendly Suffix Automaton state.
/// States with <= 4 outgoing transitions stay 100% inline (covering >95% of states);
/// high-degree hub states spill into `SpillEdge` + `SpillMap`.
const SamState = struct {
    len: u32 = 0,
    link: u32 = NONE_INDEX,
    /// Most recent confirmed continuable endpos (guaranteed `tokens[endpos + 1] != SENTINEL_TOKEN`).
    endpos: u32 = NONE_INDEX,
    /// Second most recent confirmed continuable endpos (fallback when `endpos` is near tail/sentinel).
    prev_endpos: u32 = NONE_INDEX,
    /// Total confirmed continuable occurrences observed for this equivalence class.
    occ_count: u32 = 0,
    /// Head index into `spill_pool` for transitions beyond `INLINE_EDGES` (`NONE_INDEX` if none).
    spill_head: u32 = NONE_INDEX,
    /// Continuation token observed at `endpos + 1`.
    last_next_tok: u32 = SENTINEL_TOKEN,
    /// Consecutive recent occurrences agreeing on `last_next_tok` (saturating).
    next_agree_count: u16 = 0,
    inline_len: u8 = 0,
    _pad: u8 = 0,
    inline_keys: [INLINE_EDGES]u32 = @splat(0),
    inline_vals: [INLINE_EDGES]u32 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(SamState) == 64);
}

const SpillEdge = struct {
    tok: u32,
    next_state: u32,
    next_edge: u32,
};

const SpillSlot = struct {
    state: u32 = NONE_INDEX,
    tok: u32 = 0,
    pool_idx: u32 = 0,
};

inline fn hashEdgeKey(state: u32, tok: u32) usize {
    const k: u64 = (@as(u64, state) << 32) | @as(u64, tok);
    var h = k *% 0x9e3779b97f4a7c15;
    h ^= h >> 32;
    h *%= 0xbf58476d1ce4e5b9;
    h ^= h >> 32;
    return @truncate(h);
}

/// Flat open-addressed hash table mapping `(state_id, tok) -> spill_pool index`.
/// Uses linear probing with <= 62.5% load factor and zero per-state heap allocations.
const SpillMap = struct {
    slots: []SpillSlot = &.{},
    count: usize = 0,

    fn deinit(self: *SpillMap, allocator: std.mem.Allocator) void {
        if (self.slots.len > 0) {
            allocator.free(self.slots);
        }
        self.* = .{};
    }

    fn clearRetainingCapacity(self: *SpillMap) void {
        if (self.slots.len > 0) {
            @memset(self.slots, .{});
        }
        self.count = 0;
    }

    inline fn get(self: *const SpillMap, state: u32, tok: u32) ?u32 {
        if (self.slots.len == 0) return null;
        const mask = self.slots.len - 1;
        var idx = hashEdgeKey(state, tok) & mask;
        while (true) {
            const slot = self.slots[idx];
            if (slot.state == NONE_INDEX) return null;
            if (slot.state == state and slot.tok == tok) return slot.pool_idx;
            idx = (idx + 1) & mask;
        }
    }

    fn put(self: *SpillMap, allocator: std.mem.Allocator, state: u32, tok: u32, pool_idx: u32) std.mem.Allocator.Error!void {
        if (self.slots.len == 0 or (self.count + 1) * 8 > self.slots.len * 5) {
            const new_cap: usize = if (self.slots.len == 0) 256 else self.slots.len * 2;
            try self.grow(allocator, new_cap);
        }
        self.putAssumeCapacity(state, tok, pool_idx);
    }

    fn ensureCapacityFor(self: *SpillMap, allocator: std.mem.Allocator, expected_entries: usize) std.mem.Allocator.Error!void {
        if (expected_entries == 0) return;
        const needed_slots = (expected_entries * 8 + 4) / 5;
        var cap: usize = 256;
        while (cap < needed_slots) : (cap *= 2) {}
        if (cap > self.slots.len) {
            try self.grow(allocator, cap);
        }
    }

    fn putAssumeCapacity(self: *SpillMap, state: u32, tok: u32, pool_idx: u32) void {
        std.debug.assert(self.slots.len > 0 and self.count < self.slots.len);
        const mask = self.slots.len - 1;
        var idx = hashEdgeKey(state, tok) & mask;
        while (true) {
            const slot = &self.slots[idx];
            if (slot.state == NONE_INDEX) {
                slot.* = .{ .state = state, .tok = tok, .pool_idx = pool_idx };
                self.count += 1;
                return;
            }
            if (slot.state == state and slot.tok == tok) {
                slot.pool_idx = pool_idx;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn grow(self: *SpillMap, allocator: std.mem.Allocator, new_cap: usize) std.mem.Allocator.Error!void {
        std.debug.assert(std.math.isPowerOfTwo(new_cap));
        const new_slots = try allocator.alloc(SpillSlot, new_cap);
        @memset(new_slots, .{});
        const mask = new_cap - 1;
        for (self.slots) |old| {
            if (old.state == NONE_INDEX) continue;
            var idx = hashEdgeKey(old.state, old.tok) & mask;
            while (new_slots[idx].state != NONE_INDEX) {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = old;
        }
        if (self.slots.len > 0) {
            allocator.free(self.slots);
        }
        self.slots = new_slots;
    }
};

/// Zero-weight, Metal-free Adaptive SuffixDecoding / PLD+ speculative drafter backed by an
/// online Generalized Suffix Automaton (SAM) over `u32` token IDs.
///
/// Supports O(1)-amortized token ingestion (`<= 2*N` states, compact 64-byte states with 4 inline
/// transitions + flat open-addressed spillover for high-degree hubs), exact longest-suffix lookup
/// with zero n-gram bucket eviction, 1-token delayed continuable `endpos` tracking, bounded sliding
/// compaction (`max_total_tokens` default `131_072`), and confidence-calibrated adaptive `K` up to
/// `MAX_SUFFIX_DRAFT` (including `max_k = 7` for DFlash-2 cascade).
pub const AdaptiveSuffixDrafter = struct {
    allocator: std.mem.Allocator,
    config: SuffixConfig,
    tokens: std.ArrayList(u32) = .empty,
    states: std.ArrayList(SamState) = .empty,
    spill_pool: std.ArrayList(SpillEdge) = .empty,
    spill_map: SpillMap = .{},
    sam_last: u32 = 0,
    prev_sam_state: u32 = NONE_INDEX,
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
        self.spill_map.deinit(self.allocator);
        self.spill_pool.deinit(self.allocator);
        self.states.deinit(self.allocator);
        self.tokens.deinit(self.allocator);
    }

    /// Clears both the current turn and any archived cross-turn corpus plus statistics.
    pub fn resetAll(self: *AdaptiveSuffixDrafter) void {
        self.tokens.clearRetainingCapacity();
        self.states.clearRetainingCapacity();
        self.spill_pool.clearRetainingCapacity();
        self.spill_map.clearRetainingCapacity();
        self.sam_last = 0;
        self.prev_sam_state = NONE_INDEX;
        self.turn_start = 0;
        self.last_proposed_pos = null;
        self.warm_cursor_pos = null;
        self.stats = .{};
    }

    /// Begins a new generation turn. When `config.enable_cross_turn` is true, retains the previous
    /// turn in the suffix automaton separated by `SENTINEL_TOKEN` (compacting if capacity is exceeded);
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

    pub fn samStateCount(self: *const AdaptiveSuffixDrafter) usize {
        return self.states.items.len;
    }

    pub fn samSpillEdgeCount(self: *const AdaptiveSuffixDrafter) usize {
        return self.spill_pool.items.len;
    }

    /// O(1) amortized append of one committed token (prompt or generated) to the suffix automaton.
    pub fn appendToken(self: *AdaptiveSuffixDrafter, token: u32) SuffixError!void {
        if (token == SENTINEL_TOKEN) return;
        try self.appendRawToken(token);
    }

    /// O(N) amortized append of a slice of committed tokens (e.g. prompt or accepted draft span).
    pub fn appendTokens(self: *AdaptiveSuffixDrafter, toks: []const u32) SuffixError!void {
        if (toks.len == 0) return;
        const reserve_n = @min(toks.len, self.config.max_total_tokens);
        if (self.tokens.items.len < self.config.max_total_tokens) {
            const room = self.config.max_total_tokens - self.tokens.items.len;
            const add = @min(reserve_n, room + 1);
            try self.tokens.ensureUnusedCapacity(self.allocator, add);
            try self.states.ensureUnusedCapacity(self.allocator, add * 2 + 1);
            if (add >= 256) {
                const est_spill = add / 2;
                try self.spill_pool.ensureUnusedCapacity(self.allocator, est_spill);
                try self.spill_map.ensureCapacityFor(self.allocator, self.spill_map.count + est_spill);
            }
        }
        for (toks) |tok| {
            if (tok == SENTINEL_TOKEN) continue;
            try self.appendRawToken(tok);
        }
    }

    /// Exact rollback of the current turn to `new_turn_len` tokens.
    /// Infallible: replaying an exact prefix of `tokens` uses <= the already-allocated SAM capacity.
    pub fn truncateCurrentTurn(self: *AdaptiveSuffixDrafter, new_turn_len: usize) void {
        if (new_turn_len >= self.currentTurnLen()) return;
        const target_total = self.turn_start + new_turn_len;
        self.tokens.shrinkRetainingCapacity(target_total);
        if (self.last_proposed_pos) |lp| {
            if (lp >= target_total) self.last_proposed_pos = null;
        }
        if (self.warm_cursor_pos) |wp| {
            if (wp >= target_total) self.warm_cursor_pos = null;
        }
        self.rebuildSamFromPrefixAssumeCapacity();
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
        const reserve_n = @min(shadow_toks.len + 1, self.config.max_total_tokens);
        if (self.tokens.items.len < self.config.max_total_tokens) {
            const room = self.config.max_total_tokens - self.tokens.items.len;
            const add = @min(reserve_n, room + 1);
            try self.tokens.ensureUnusedCapacity(self.allocator, add);
            try self.states.ensureUnusedCapacity(self.allocator, add * 2 + 1);
        }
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

    /// Read-only inspection of the current longest continuable suffix match in the SAM
    /// without mutating drafter statistics or cursor state.
    pub fn longestSuffixMatch(self: *const AdaptiveSuffixDrafter) SuffixMatchInfo {
        const toks = self.tokens.items;
        const turn_len = self.currentTurnLen();
        if (turn_len < self.config.min_match or self.states.items.len == 0 or self.sam_last == 0) {
            return .{};
        }
        const last_idx = toks.len - 1;
        var v = self.sam_last;
        while (v != 0) {
            const st = self.states.items[v];
            if (st.len < self.config.min_match) break;
            const mlen = @min(@as(usize, st.len), @min(turn_len, self.config.max_match));
            const cands = [2]u32{ st.endpos, st.prev_endpos };
            for (cands) |cand_u32| {
                if (cand_u32 == NONE_INDEX) continue;
                const c: usize = cand_u32;
                if (c >= last_idx or c + 1 >= toks.len) continue;
                if (toks[c + 1] == SENTINEL_TOKEN) continue;
                if (!hasEnoughContinuation(toks, last_idx, self.turn_start, c, mlen, self.config.min_draft)) continue;
                const cons = self.collectConsensus(v, toks[c + 1], self.config.min_match);
                return .{
                    .match_len = mlen,
                    .endpos = c,
                    .occ_count = st.occ_count,
                    .consensus = cons,
                };
            }
            v = st.link;
        }
        return .{};
    }

    /// Queries the suffix automaton for the current turn's trailing context.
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
        if (turn_len < self.config.min_match or self.states.items.len == 0 or self.sam_last == 0) return out;

        // Adaptive minimum match length tightens when rolling acceptance is poor or misses stack up.
        var extra_match: usize = 0;
        if (self.stats.ema_accept_rate < self.config.min_hit_rate) {
            extra_match += 1;
        }
        if (self.stats.consecutive_zero_accepts >= 2) {
            extra_match += @min(self.stats.consecutive_zero_accepts - 1, @as(usize, 3));
        }
        const effective_min_match: usize = @min(self.config.min_match + extra_match, self.config.max_match);
        if (turn_len < effective_min_match) return out;

        const last_idx = toks.len - 1;
        var best_pos: usize = 0;
        var best_match_len: usize = 0;
        var best_score: usize = 0;
        var best_next_tok: u32 = SENTINEL_TOKEN;
        var best_is_current: bool = false;
        var best_is_warm: bool = false;
        var best_state: u32 = NONE_INDEX;

        // 1. Check warm-cursor continuation directly (+16 ranking bonus) in O(max_match).
        if (self.warm_cursor_pos) |wp| {
            const warm_cands = [2]usize{ wp, wp +| 1 };
            for (warm_cands) |c| {
                if (c >= last_idx or c + 1 >= toks.len) continue;
                const next_tok = toks[c + 1];
                if (next_tok == SENTINEL_TOKEN) continue;

                const max_back_q: usize = last_idx - self.turn_start + 1;
                const max_back_c: usize = c + 1;
                const max_ext: usize = @min(self.config.max_match, @min(max_back_q, max_back_c));
                var mlen: usize = 0;
                while (mlen < max_ext) : (mlen += 1) {
                    const q_tok = toks[last_idx - mlen];
                    const c_tok = toks[c - mlen];
                    if (q_tok == SENTINEL_TOKEN or c_tok == SENTINEL_TOKEN or q_tok != c_tok) break;
                }
                if (mlen < effective_min_match) continue;
                if (!hasEnoughContinuation(toks, last_idx, self.turn_start, c, mlen, self.config.min_draft)) continue;

                const score = mlen + WARM_CURSOR_SCORE_BONUS;
                if (score > best_score) {
                    best_score = score;
                    best_match_len = mlen;
                    best_pos = c;
                    best_next_tok = next_tok;
                    best_is_current = (c >= self.turn_start);
                    best_is_warm = true;
                    best_state = NONE_INDEX;
                }
            }
        }

        // 2. Walk the SAM suffix-link chain from `sam_last`: the first state with a continuable
        //    endpos is guaranteed to be the exact longest suffix match across the entire indexed
        //    history (zero n-gram hash-bucket eviction).
        var v = self.sam_last;
        while (v != 0) {
            const st = self.states.items[v];
            if (st.len < effective_min_match) break;
            const mlen = @min(@as(usize, st.len), @min(turn_len, self.config.max_match));

            var matched_in_state = false;
            const cands = [2]u32{ st.endpos, st.prev_endpos };
            for (cands) |cand_u32| {
                if (cand_u32 == NONE_INDEX) continue;
                const c: usize = cand_u32;
                if (c >= last_idx or c + 1 >= toks.len) continue;
                const next_tok = toks[c + 1];
                if (next_tok == SENTINEL_TOKEN) continue;
                std.debug.assert(exactSuffixMatches(toks, last_idx, c, mlen));
                if (!hasEnoughContinuation(toks, last_idx, self.turn_start, c, mlen, self.config.min_draft)) continue;

                const is_warm = if (self.warm_cursor_pos) |wp| (c == wp or c == wp + 1) else false;
                const score: usize = mlen + (if (is_warm) WARM_CURSOR_SCORE_BONUS else 0);
                if (score > best_score) {
                    best_score = score;
                    best_match_len = mlen;
                    best_pos = c;
                    best_next_tok = next_tok;
                    best_is_current = (c >= self.turn_start);
                    best_is_warm = is_warm;
                    best_state = v;
                }
                matched_in_state = true;
                break;
            }
            if (matched_in_state) break;
            v = st.link;
        }

        if (best_match_len < effective_min_match) {
            self.last_proposed_pos = null;
            return out;
        }

        const consensus_start = if (best_state != NONE_INDEX) best_state else self.sam_last;
        const consensus = self.collectConsensus(consensus_start, best_next_tok, effective_min_match);

        // Calibrated confidence in [0, 1]: increases smoothly with match length and continuation
        // consensus, modulated by rolling empirical acceptance rate.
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

        // Confidence-calibrated adaptive draft length:
        // - Short matches (`match_len < 6`, low consensus) stay conservative (`2..4` tokens).
        // - Long / high-confidence matches (`match_len >= 6` or strong consensus/warm cursor)
        //   scale smoothly up to `max_cap` (including `K=7` for Phase 3 DFlash-2 cascade).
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
                (0.50 + 0.50 * confidence),
            1.0,
            max_cap_f,
        );
        var desired_len: usize = @intFromFloat(@round(raw_target_f));
        if (best_match_len < 6 and confidence < 0.65 and consensus < 3 and !best_is_warm and self.config.draft_length_multiplier <= 2.0) {
            const short_cap: usize = if (best_match_len <= self.config.min_match) 3 else 4;
            desired_len = @min(desired_len, short_cap);
        }
        desired_len = @max(self.config.min_draft, @min(max_cap, desired_len));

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

    fn collectConsensus(
        self: *const AdaptiveSuffixDrafter,
        start_state: u32,
        next_tok: u32,
        min_len: usize,
    ) usize {
        var consensus: usize = 1;
        var u = start_state;
        var hops: usize = 0;
        while (u != 0 and hops < MAX_CONSENSUS_HOPS) : (hops += 1) {
            const st = self.states.items[u];
            if (st.len < min_len) break;
            if (st.last_next_tok == next_tok) {
                consensus = @max(consensus, @as(usize, st.next_agree_count));
                if (consensus >= 16) break;
            }
            u = st.link;
        }
        return consensus;
    }

    inline fn getEdge(self: *const AdaptiveSuffixDrafter, state_id: u32, tok: u32) u32 {
        const st = &self.states.items[state_id];
        const n: usize = st.inline_len;
        for (0..n) |i| {
            if (st.inline_keys[i] == tok) return st.inline_vals[i];
        }
        if (st.spill_head == NONE_INDEX) return NONE_INDEX;
        const pool_idx = self.spill_map.get(state_id, tok) orelse return NONE_INDEX;
        return self.spill_pool.items[pool_idx].next_state;
    }

    fn setEdge(self: *AdaptiveSuffixDrafter, state_id: u32, tok: u32, target: u32) std.mem.Allocator.Error!void {
        const st = &self.states.items[state_id];
        const n: usize = st.inline_len;
        for (0..n) |i| {
            if (st.inline_keys[i] == tok) {
                st.inline_vals[i] = target;
                return;
            }
        }
        if (n < INLINE_EDGES) {
            st.inline_keys[n] = tok;
            st.inline_vals[n] = target;
            st.inline_len = @intCast(n + 1);
            return;
        }
        if (self.spill_map.get(state_id, tok)) |pool_idx| {
            self.spill_pool.items[pool_idx].next_state = target;
            return;
        }
        const new_pool_idx: u32 = @intCast(self.spill_pool.items.len);
        try self.spill_pool.append(self.allocator, .{
            .tok = tok,
            .next_state = target,
            .next_edge = self.states.items[state_id].spill_head,
        });
        errdefer _ = self.spill_pool.pop();
        try self.spill_map.put(self.allocator, state_id, tok, new_pool_idx);
        self.states.items[state_id].spill_head = new_pool_idx;
    }

    fn setEdgeAssumeCapacity(self: *AdaptiveSuffixDrafter, state_id: u32, tok: u32, target: u32) void {
        const st = &self.states.items[state_id];
        const n: usize = st.inline_len;
        for (0..n) |i| {
            if (st.inline_keys[i] == tok) {
                st.inline_vals[i] = target;
                return;
            }
        }
        if (n < INLINE_EDGES) {
            st.inline_keys[n] = tok;
            st.inline_vals[n] = target;
            st.inline_len = @intCast(n + 1);
            return;
        }
        if (self.spill_map.get(state_id, tok)) |pool_idx| {
            self.spill_pool.items[pool_idx].next_state = target;
            return;
        }
        const new_pool_idx: u32 = @intCast(self.spill_pool.items.len);
        self.spill_pool.appendAssumeCapacity(.{
            .tok = tok,
            .next_state = target,
            .next_edge = self.states.items[state_id].spill_head,
        });
        self.spill_map.putAssumeCapacity(state_id, tok, new_pool_idx);
        self.states.items[state_id].spill_head = new_pool_idx;
    }

    fn cloneState(self: *AdaptiveSuffixDrafter, q: u32, new_len: u32) std.mem.Allocator.Error!u32 {
        const clone_id: u32 = @intCast(self.states.items.len);
        const q_copy = self.states.items[q];
        try self.states.append(self.allocator, .{
            .len = new_len,
            .link = q_copy.link,
            .endpos = q_copy.endpos,
            .prev_endpos = q_copy.prev_endpos,
            .occ_count = q_copy.occ_count,
            .spill_head = NONE_INDEX,
            .last_next_tok = q_copy.last_next_tok,
            .next_agree_count = q_copy.next_agree_count,
            .inline_len = q_copy.inline_len,
            .inline_keys = q_copy.inline_keys,
            .inline_vals = q_copy.inline_vals,
        });
        var e = q_copy.spill_head;
        while (e != NONE_INDEX) {
            const edge = self.spill_pool.items[e];
            const new_pool_idx: u32 = @intCast(self.spill_pool.items.len);
            try self.spill_pool.append(self.allocator, .{
                .tok = edge.tok,
                .next_state = edge.next_state,
                .next_edge = self.states.items[clone_id].spill_head,
            });
            errdefer _ = self.spill_pool.pop();
            try self.spill_map.put(self.allocator, clone_id, edge.tok, new_pool_idx);
            self.states.items[clone_id].spill_head = new_pool_idx;
            e = edge.next_edge;
        }
        return clone_id;
    }

    fn cloneStateAssumeCapacity(self: *AdaptiveSuffixDrafter, q: u32, new_len: u32) u32 {
        const clone_id: u32 = @intCast(self.states.items.len);
        const q_copy = self.states.items[q];
        self.states.appendAssumeCapacity(.{
            .len = new_len,
            .link = q_copy.link,
            .endpos = q_copy.endpos,
            .prev_endpos = q_copy.prev_endpos,
            .occ_count = q_copy.occ_count,
            .spill_head = NONE_INDEX,
            .last_next_tok = q_copy.last_next_tok,
            .next_agree_count = q_copy.next_agree_count,
            .inline_len = q_copy.inline_len,
            .inline_keys = q_copy.inline_keys,
            .inline_vals = q_copy.inline_vals,
        });
        var e = q_copy.spill_head;
        while (e != NONE_INDEX) {
            const edge = self.spill_pool.items[e];
            const new_pool_idx: u32 = @intCast(self.spill_pool.items.len);
            self.spill_pool.appendAssumeCapacity(.{
                .tok = edge.tok,
                .next_state = edge.next_state,
                .next_edge = self.states.items[clone_id].spill_head,
            });
            self.spill_map.putAssumeCapacity(clone_id, edge.tok, new_pool_idx);
            self.states.items[clone_id].spill_head = new_pool_idx;
            e = edge.next_edge;
        }
        return clone_id;
    }

    /// Marks `pos_prev` as a confirmed continuable endpos (followed by non-sentinel `next_tok`)
    /// along the suffix-link chain of `start_state`. Bounded to `MAX_LINK_PROPAGATE` hops for
    /// already-initialized states; walks past the cap only while initializing `endpos == NONE_INDEX`
    /// (at most once per state lifetime, preserving O(1) amortized ingest).
    fn confirmContinuable(self: *AdaptiveSuffixDrafter, start_state: u32, pos_prev: u32, next_tok: u32) void {
        var u = start_state;
        var hops: usize = 0;
        while (u != 0 and u != NONE_INDEX) {
            const st = &self.states.items[u];
            const was_unset = (st.endpos == NONE_INDEX);
            if (hops >= MAX_LINK_PROPAGATE and !was_unset) break;

            if (st.endpos != pos_prev) {
                if (!was_unset) {
                    st.prev_endpos = st.endpos;
                }
                st.endpos = pos_prev;
                st.occ_count +|= 1;
                if (st.last_next_tok == next_tok) {
                    st.next_agree_count +|= 1;
                } else {
                    st.last_next_tok = next_tok;
                    st.next_agree_count = 1;
                }
            }
            u = st.link;
            hops += 1;
        }
    }

    /// Standard online Generalized Suffix Automaton extension for one non-sentinel token.
    fn samExtend(self: *AdaptiveSuffixDrafter, tok: u32) std.mem.Allocator.Error!void {
        if (self.states.items.len == 0) {
            try self.states.append(self.allocator, .{});
            self.sam_last = 0;
        }

        const last = self.sam_last;
        const next_len = self.states.items[last].len + 1;

        // Generalized SAM reuse case: transition from `last` already exists (cross-turn prefix replay).
        const existing_q = self.getEdge(last, tok);
        if (existing_q != NONE_INDEX) {
            if (self.states.items[existing_q].len == next_len) {
                self.sam_last = existing_q;
                return;
            }
            const clone_id = try self.cloneState(existing_q, next_len);
            var p: u32 = last;
            while (p != NONE_INDEX and self.getEdge(p, tok) == existing_q) {
                try self.setEdge(p, tok, clone_id);
                p = self.states.items[p].link;
            }
            self.states.items[existing_q].link = clone_id;
            self.sam_last = clone_id;
            return;
        }

        const cur_id: u32 = @intCast(self.states.items.len);
        try self.states.append(self.allocator, .{
            .len = next_len,
            .link = NONE_INDEX,
        });

        var p: u32 = last;
        while (p != NONE_INDEX and self.getEdge(p, tok) == NONE_INDEX) {
            try self.setEdge(p, tok, cur_id);
            p = self.states.items[p].link;
        }

        if (p == NONE_INDEX) {
            self.states.items[cur_id].link = 0;
        } else {
            const q = self.getEdge(p, tok);
            if (self.states.items[p].len + 1 == self.states.items[q].len) {
                self.states.items[cur_id].link = q;
            } else {
                const clone_id = try self.cloneState(q, self.states.items[p].len + 1);
                while (p != NONE_INDEX and self.getEdge(p, tok) == q) {
                    try self.setEdge(p, tok, clone_id);
                    p = self.states.items[p].link;
                }
                self.states.items[q].link = clone_id;
                self.states.items[cur_id].link = clone_id;
            }
        }
        self.sam_last = cur_id;
    }

    fn samExtendAssumeCapacity(self: *AdaptiveSuffixDrafter, tok: u32) void {
        if (self.states.items.len == 0) {
            self.states.appendAssumeCapacity(.{});
            self.sam_last = 0;
        }

        const last = self.sam_last;
        const next_len = self.states.items[last].len + 1;

        const existing_q = self.getEdge(last, tok);
        if (existing_q != NONE_INDEX) {
            if (self.states.items[existing_q].len == next_len) {
                self.sam_last = existing_q;
                return;
            }
            const clone_id = self.cloneStateAssumeCapacity(existing_q, next_len);
            var p: u32 = last;
            while (p != NONE_INDEX and self.getEdge(p, tok) == existing_q) {
                self.setEdgeAssumeCapacity(p, tok, clone_id);
                p = self.states.items[p].link;
            }
            self.states.items[existing_q].link = clone_id;
            self.sam_last = clone_id;
            return;
        }

        const cur_id: u32 = @intCast(self.states.items.len);
        self.states.appendAssumeCapacity(.{
            .len = next_len,
            .link = NONE_INDEX,
        });

        var p: u32 = last;
        while (p != NONE_INDEX and self.getEdge(p, tok) == NONE_INDEX) {
            self.setEdgeAssumeCapacity(p, tok, cur_id);
            p = self.states.items[p].link;
        }

        if (p == NONE_INDEX) {
            self.states.items[cur_id].link = 0;
        } else {
            const q = self.getEdge(p, tok);
            if (self.states.items[p].len + 1 == self.states.items[q].len) {
                self.states.items[cur_id].link = q;
            } else {
                const clone_id = self.cloneStateAssumeCapacity(q, self.states.items[p].len + 1);
                while (p != NONE_INDEX and self.getEdge(p, tok) == q) {
                    self.setEdgeAssumeCapacity(p, tok, clone_id);
                    p = self.states.items[p].link;
                }
                self.states.items[q].link = clone_id;
                self.states.items[cur_id].link = clone_id;
            }
        }
        self.sam_last = cur_id;
    }

    fn appendRawToken(self: *AdaptiveSuffixDrafter, token: u32) SuffixError!void {
        try self.tokens.ensureUnusedCapacity(self.allocator, 1);
        const idx = self.tokens.items.len;

        if (token == SENTINEL_TOKEN) {
            self.tokens.appendAssumeCapacity(SENTINEL_TOKEN);
            self.sam_last = 0;
            self.prev_sam_state = NONE_INDEX;
            return;
        }

        // Confirm the previous token's state only now that a non-sentinel continuation exists.
        if (self.prev_sam_state != NONE_INDEX) {
            self.confirmContinuable(self.prev_sam_state, @intCast(idx - 1), token);
        }
        try self.samExtend(token);
        self.prev_sam_state = self.sam_last;
        self.tokens.appendAssumeCapacity(token);

        if (self.tokens.items.len > self.config.max_total_tokens) {
            try self.compactArchive();
        }
    }

    fn rebuildSamFromPrefixAssumeCapacity(self: *AdaptiveSuffixDrafter) void {
        self.states.clearRetainingCapacity();
        self.spill_pool.clearRetainingCapacity();
        self.spill_map.clearRetainingCapacity();
        self.sam_last = 0;
        self.prev_sam_state = NONE_INDEX;

        for (self.tokens.items, 0..) |tok, idx| {
            if (tok == SENTINEL_TOKEN) {
                self.sam_last = 0;
                self.prev_sam_state = NONE_INDEX;
                continue;
            }
            if (self.prev_sam_state != NONE_INDEX) {
                self.confirmContinuable(self.prev_sam_state, @intCast(idx - 1), tok);
            }
            self.samExtendAssumeCapacity(tok);
            self.prev_sam_state = self.sam_last;
        }
    }

    fn rebuildSamFromTokens(self: *AdaptiveSuffixDrafter) SuffixError!void {
        self.states.clearRetainingCapacity();
        self.spill_pool.clearRetainingCapacity();
        self.spill_map.clearRetainingCapacity();
        self.sam_last = 0;
        self.prev_sam_state = NONE_INDEX;

        if (self.tokens.items.len > 0) {
            try self.states.ensureTotalCapacity(self.allocator, self.tokens.items.len * 2 + 1);
        }
        for (self.tokens.items, 0..) |tok, idx| {
            if (tok == SENTINEL_TOKEN) {
                self.sam_last = 0;
                self.prev_sam_state = NONE_INDEX;
                continue;
            }
            if (self.prev_sam_state != NONE_INDEX) {
                self.confirmContinuable(self.prev_sam_state, @intCast(idx - 1), tok);
            }
            try self.samExtend(tok);
            self.prev_sam_state = self.sam_last;
        }
    }

    fn compactArchive(self: *AdaptiveSuffixDrafter) SuffixError!void {
        const keep_target: usize = self.config.max_total_tokens / 2;
        if (self.tokens.items.len <= keep_target) return;

        const drop = self.tokens.items.len - keep_target;
        const kept_len = self.tokens.items.len - drop;
        std.mem.copyForwards(u32, self.tokens.items[0..kept_len], self.tokens.items[drop..]);
        self.tokens.shrinkRetainingCapacity(kept_len);

        // Slide turn_start cleanly; if a single turn alone exceeded max_total_tokens (e.g. 1M context),
        // retain the most recent `keep_target` tokens of that active turn so RAM stays strictly bounded.
        self.turn_start = if (self.turn_start >= drop) self.turn_start - drop else 0;
        if (self.last_proposed_pos) |lp| {
            self.last_proposed_pos = if (lp >= drop) lp - drop else null;
        }
        if (self.warm_cursor_pos) |wp| {
            self.warm_cursor_pos = if (wp >= drop) wp - drop else null;
        }

        try self.rebuildSamFromTokens();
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

fn hasEnoughContinuation(
    tokens: []const u32,
    last_idx: usize,
    turn_start: usize,
    pos: usize,
    match_len: usize,
    min_draft: usize,
) bool {
    if (pos >= last_idx or pos + 1 >= tokens.len) return false;
    const stride = last_idx - pos;
    const periodic = (pos >= turn_start and stride >= 2 and match_len >= stride);

    var avail: usize = 0;
    var cursor: usize = pos + 1;
    while (avail < min_draft) {
        if (cursor >= tokens.len) {
            if (periodic) {
                cursor = pos + 1 + ((cursor - (pos + 1)) % stride);
            } else {
                break;
            }
        }
        if (tokens[cursor] == SENTINEL_TOKEN) break;
        avail += 1;
        cursor += 1;
    }
    return avail >= min_draft;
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
