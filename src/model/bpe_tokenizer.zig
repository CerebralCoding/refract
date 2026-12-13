const std = @import("std");
const tokenizer_mod = @import("tokenizer.zig");

pub const TokenizerError = tokenizer_mod.TokenizerError;
pub const SpecialTokens = tokenizer_mod.SpecialTokens;
pub const EncodeOptions = tokenizer_mod.EncodeOptions;
pub const DecodeOptions = tokenizer_mod.DecodeOptions;
pub const PromptOrigin = tokenizer_mod.PromptOrigin;
pub const PromptSpan = tokenizer_mod.PromptSpan;

pub const BpeLoadError = error{
    InvalidJson,
    InvalidFormat,
    UnsupportedTokenizerModel,
    EmptyVocabulary,
    EmptyTokenPiece,
    DuplicateToken,
    InvalidVocabulary,
    InvalidMerge,
    InvalidAddedToken,
    InvalidSpecialTokenId,
};

/// Canonical GPT-2 / LLaMA / SmolLM2 byte-to-Unicode bijection (`bytes_to_unicode`).
/// Maps every byte 0x00..0xFF bijectively to a printable Unicode scalar value in U+0021..U+0143.
pub const BYTE_TO_CP: [256]u21 = blk: {
    @setEvalBranchQuota(10000);
    var table: [256]u21 = undefined;
    var direct: [256]bool = @splat(false);
    for ('!'..('~' + 1)) |b| direct[b] = true;
    for (0xA1..0xAD) |b| direct[b] = true;
    for (0xAE..0x100) |b| direct[b] = true;

    var extra: u21 = 0;
    for (0..256) |b| {
        if (direct[b]) {
            table[b] = @intCast(b);
        } else {
            table[b] = 256 + extra;
            extra += 1;
        }
    }
    break :blk table;
};

pub const MAX_MAPPED_CP: usize = 256 + 68;

/// Inverse of `BYTE_TO_CP`: maps any byte-level Unicode scalar value back to its original byte.
pub const CP_TO_BYTE: [MAX_MAPPED_CP]?u8 = blk: {
    @setEvalBranchQuota(10000);
    var table: [MAX_MAPPED_CP]?u8 = @splat(null);
    for (0..256) |b| {
        table[BYTE_TO_CP[b]] = @intCast(b);
    }
    break :blk table;
};

pub fn byteToUnicodeCodepoint(b: u8) u21 {
    return BYTE_TO_CP[b];
}

pub fn unicodeCodepointToByte(cp: u21) ?u8 {
    if (cp >= MAX_MAPPED_CP) return null;
    return CP_TO_BYTE[cp];
}

pub fn byteToUtf8(b: u8, buf: *[4]u8) []const u8 {
    const len = std.unicode.utf8Encode(BYTE_TO_CP[b], buf) catch unreachable;
    return buf[0..len];
}

pub const PreTokenizerConfig = struct {
    individual_digits: bool = false,
    max_digit_run: usize = 0, // 0 = unlimited (\p{N}+), e.g. 3 for LLaMA-3 (\p{N}{1,3})
    cl100k_regex: bool = false, // CL100K/tiktoken Split regex ([^\r\n\p{L}\p{N}]?...)
    include_marks: bool = false, // Unicode combining marks (\p{M}) in word/punct classes
};

const MergeTarget = struct {
    rank: u32,
    merged_id: u32,
};

const AddedToken = struct {
    id: u32,
    content: []const u8, // slice into owned `pieces[id]`
    special: bool,
};

const AddedBucket = struct {
    start: u32 = 0,
    len: u32 = 0,
};

const MAX_CACHED_WORD_BYTES: usize = 128;
const WORD_CACHE_SHARDS: usize = 16;
const WORD_CACHE_SHARD_MAX_ENTRIES: usize = 1024;
const WORD_CACHE_SHARD_MAX_KEY_BYTES: usize = 64 * 1024;
const WORD_CACHE_SHARD_MAX_TOKENS: usize = 4096;

const CachedTokenSpan = struct {
    start: u32,
    len: u32,
};

const KeySpan = struct {
    start: u32,
    len: u16,
};

const KeySpanContext = struct {
    keys: []const u8,

    pub fn hash(self: KeySpanContext, span: KeySpan) u64 {
        return std.hash.Wyhash.hash(0, self.keys[span.start .. span.start + span.len]);
    }

    pub fn eql(self: KeySpanContext, a: KeySpan, b: KeySpan) bool {
        if (a.len != b.len) return false;
        return std.mem.eql(u8, self.keys[a.start .. a.start + a.len], self.keys[b.start .. b.start + b.len]);
    }
};

const KeySliceAdapter = struct {
    keys: []const u8,

    pub fn hash(_: KeySliceAdapter, slice: []const u8) u64 {
        return std.hash.Wyhash.hash(0, slice);
    }

    pub fn eql(self: KeySliceAdapter, slice: []const u8, b: KeySpan) bool {
        if (slice.len != b.len) return false;
        return std.mem.eql(u8, slice, self.keys[b.start .. b.start + b.len]);
    }
};

const WordCacheShard = struct {
    lock: std.atomic.Value(u32) = .init(0),
    map: std.HashMapUnmanaged(KeySpan, CachedTokenSpan, KeySpanContext, std.hash_map.default_max_load_percentage) = .empty,
    key_pool: std.ArrayList(u8) = .empty,
    tok_pool: std.ArrayList(u32) = .empty,

    inline fn acquire(self: *WordCacheShard) void {
        while (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    inline fn release(self: *WordCacheShard) void {
        self.lock.store(0, .release);
    }

    fn deinit(self: *WordCacheShard, allocator: std.mem.Allocator) void {
        self.map.deinit(allocator);
        self.key_pool.deinit(allocator);
        self.tok_pool.deinit(allocator);
    }

    fn clearRetainingCapacity(self: *WordCacheShard) void {
        self.map.clearRetainingCapacity();
        self.key_pool.clearRetainingCapacity();
        self.tok_pool.clearRetainingCapacity();
    }
};

/// Persistent, thread-safe, bounded sharded word cache shared across `encode*` calls.
/// Keys are stored by offset in an owned `key_pool` so entries safely outlive caller input buffers.
pub const EncodeWordCache = struct {
    shards: [WORD_CACHE_SHARDS]WordCacheShard = @splat(.{}),

    pub fn deinit(self: *EncodeWordCache, allocator: std.mem.Allocator) void {
        for (&self.shards) |*shard| {
            shard.deinit(allocator);
        }
    }

    inline fn shardFor(self: *EncodeWordCache, word: []const u8) *WordCacheShard {
        const h = std.hash.Wyhash.hash(0, word);
        return &self.shards[@intCast(h & (WORD_CACHE_SHARDS - 1))];
    }

    fn lookupAndAppend(
        self: *EncodeWordCache,
        word: []const u8,
        out_allocator: std.mem.Allocator,
        out_ids: *std.ArrayList(u32),
    ) std.mem.Allocator.Error!bool {
        if (word.len > MAX_CACHED_WORD_BYTES) return false;
        const shard = self.shardFor(word);
        shard.acquire();
        defer shard.release();

        if (shard.map.count() == 0) return false;
        const adapter = KeySliceAdapter{ .keys = shard.key_pool.items };
        if (shard.map.getAdapted(word, adapter)) |span| {
            try out_ids.appendSlice(out_allocator, shard.tok_pool.items[span.start .. span.start + span.len]);
            return true;
        }
        return false;
    }

    fn insert(
        self: *EncodeWordCache,
        cache_allocator: std.mem.Allocator,
        word: []const u8,
        tokens: []const u32,
    ) void {
        if (word.len == 0 or word.len > MAX_CACHED_WORD_BYTES or tokens.len == 0 or tokens.len > WORD_CACHE_SHARD_MAX_TOKENS) return;
        const shard = self.shardFor(word);
        shard.acquire();
        defer shard.release();

        const adapter = KeySliceAdapter{ .keys = shard.key_pool.items };
        if (shard.map.count() > 0 and shard.map.containsAdapted(word, adapter)) return;

        if (shard.map.count() >= WORD_CACHE_SHARD_MAX_ENTRIES or
            shard.key_pool.items.len + word.len > WORD_CACHE_SHARD_MAX_KEY_BYTES or
            shard.tok_pool.items.len + tokens.len > WORD_CACHE_SHARD_MAX_TOKENS)
        {
            shard.clearRetainingCapacity();
        }

        const key_start: u32 = @intCast(shard.key_pool.items.len);
        const tok_start: u32 = @intCast(shard.tok_pool.items.len);
        shard.key_pool.appendSlice(cache_allocator, word) catch return;
        shard.tok_pool.appendSlice(cache_allocator, tokens) catch {
            shard.key_pool.items.len = key_start;
            return;
        };
        const ctx = KeySpanContext{ .keys = shard.key_pool.items };
        shard.map.putContext(cache_allocator, .{
            .start = key_start,
            .len = @intCast(word.len),
        }, .{
            .start = tok_start,
            .len = @intCast(tokens.len),
        }, ctx) catch {
            shard.key_pool.items.len = key_start;
            shard.tok_pool.items.len = tok_start;
        };
    }
};

fn packPair(left: u32, right: u32) u64 {
    return (@as(u64, left) << 32) | @as(u64, right);
}

fn jsonIntToU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |n| if (n < 0) null else std.math.cast(u32, n),
        else => null,
    };
}

fn addedTokenBucketOrder(_: void, a: AddedToken, b: AddedToken) bool {
    const ab = a.content[0];
    const bb = b.content[0];
    if (ab != bb) return ab < bb;
    if (a.content.len != b.content.len) return a.content.len > b.content.len;
    return a.id < b.id;
}

fn inspectPreTokenizer(val: std.json.Value, cfg: *PreTokenizerConfig) void {
    const obj = switch (val) {
        .object => |o| o,
        else => return,
    };
    const type_val = obj.get("type") orelse return;
    const type_str = switch (type_val) {
        .string => |s| s,
        else => return,
    };

    if (std.mem.eql(u8, type_str, "Sequence")) {
        const list_val = obj.get("pretokenizers") orelse return;
        const arr = switch (list_val) {
            .array => |a| a,
            else => return,
        };
        for (arr.items) |child| inspectPreTokenizer(child, cfg);
    } else if (std.mem.eql(u8, type_str, "Digits")) {
        if (obj.get("individual_digits")) |ind_val| {
            switch (ind_val) {
                .bool => |b| if (b) {
                    cfg.individual_digits = true;
                },
                else => {},
            }
        }
    } else if (std.mem.eql(u8, type_str, "Split")) {
        if (obj.get("pattern")) |pat_val| {
            switch (pat_val) {
                .object => |pat_obj| {
                    if (pat_obj.get("Regex")) |rx_val| {
                        switch (rx_val) {
                            .string => |rx| {
                                if (std.mem.indexOf(u8, rx, "[^\\r\\n\\p{L}\\p{N}]?") != null) {
                                    cfg.cl100k_regex = true;
                                }
                                if (std.mem.indexOf(u8, rx, "\\p{M}") != null) {
                                    cfg.include_marks = true;
                                }
                                if (std.mem.indexOf(u8, rx, "\\p{N}{1,3}") != null) {
                                    cfg.max_digit_run = 3;
                                } else if (std.mem.indexOf(u8, rx, "\\p{N}") != null and
                                    std.mem.indexOf(u8, rx, "\\p{N}+") == null and
                                    std.mem.indexOf(u8, rx, "\\p{N}{") == null)
                                {
                                    cfg.individual_digits = true;
                                }
                            },
                            else => {},
                        }
                    }
                },
                else => {},
            }
        }
    }
}

fn asciiLower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + ('a' - 'A') else c;
}

fn matchContractionLen(text: []const u8, pos: usize) usize {
    if (pos >= text.len or text[pos] != '\'') return 0;
    if (pos + 2 < text.len) {
        const c1 = asciiLower(text[pos + 1]);
        const c2 = asciiLower(text[pos + 2]);
        if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
            return 3;
        }
    }
    if (pos + 1 < text.len) {
        const c1 = asciiLower(text[pos + 1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
            return 2;
        }
    }
    return 0;
}

const DecodedChar = struct {
    cp: u21,
    len: usize,
    valid_utf8: bool,
};

fn decodeCharAt(text: []const u8, pos: usize) DecodedChar {
    const seq_len = std.unicode.utf8ByteSequenceLength(text[pos]) catch {
        return .{ .cp = text[pos], .len = 1, .valid_utf8 = false };
    };
    if (pos + seq_len > text.len) {
        return .{ .cp = text[pos], .len = 1, .valid_utf8 = false };
    }
    const cp = std.unicode.utf8Decode(text[pos .. pos + seq_len]) catch {
        return .{ .cp = text[pos], .len = 1, .valid_utf8 = false };
    };
    return .{ .cp = cp, .len = seq_len, .valid_utf8 = true };
}

fn isWhitespaceCp(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x0B, 0x0C, 0x0085, 0x00A0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn isDigitCp(cp: u21) bool {
    return cp >= '0' and cp <= '9';
}

fn isMarkCp(cp: u21) bool {
    return switch (cp) {
        0x0300...0x036F, // Combining Diacritical Marks
        0x0483...0x0489, // Cyrillic combining marks
        0x0591...0x05BD,
        0x05BF,
        0x05C1...0x05C2,
        0x05C4...0x05C5,
        0x05C7, // Hebrew marks
        0x0610...0x061A,
        0x064B...0x065F,
        0x0670,
        0x06D6...0x06DC,
        0x06DF...0x06E4,
        0x06E7...0x06E8,
        0x06EA...0x06ED, // Arabic marks
        0x0900...0x0903,
        0x093A...0x093C,
        0x093E...0x094F,
        0x0951...0x0957,
        0x0962...0x0963, // Devanagari marks
        0x1AB0...0x1AFF, // Combining Diacritical Marks Extended
        0x1DC0...0x1DFF, // Combining Diacritical Marks Supplement
        0x20D0...0x20FF, // Combining Diacritical Marks for Symbols
        0x302A...0x302F,
        0x3099...0x309A, // CJK / Kana combining marks
        0xFE00...0xFE0F, // Variation Selectors
        0xFE20...0xFE2F, // Combining Half Marks
        0xE0100...0xE01EF, // Variation Selectors Supplement
        => true,
        else => false,
    };
}

fn isLetterCp(dc: DecodedChar) bool {
    if (!dc.valid_utf8) return false;
    const cp = dc.cp;
    if ((cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z')) return true;
    if (cp < 0x80) return false;
    if (isWhitespaceCp(cp)) return false;
    if (isMarkCp(cp)) return false;
    // Common Unicode punctuation / symbol ranges treated as non-letter.
    return switch (cp) {
        0x00A1...0x00BF,
        0x00D7,
        0x00F7,
        0x2000...0x206F,
        0x2190...0x2BFF,
        0x3000...0x303F,
        0xFE00...0xFE6F,
        0xFF00...0xFF0F,
        0xFF1A...0xFF20,
        0xFF3B...0xFF40,
        0xFF5B...0xFF65,
        0x1F000...0x1FFFF,
        => false,
        else => true,
    };
}

fn isWordChar(dc: DecodedChar, include_marks: bool) bool {
    return isLetterCp(dc) or (include_marks and dc.valid_utf8 and isMarkCp(dc.cp));
}

fn isPunctChar(dc: DecodedChar, include_marks: bool) bool {
    return !isWhitespaceCp(dc.cp) and !isWordChar(dc, include_marks) and !isDigitCp(dc.cp);
}

inline fn isAsciiLetter(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z');
}

inline fn isAsciiDigit(b: u8) bool {
    return b >= '0' and b <= '9';
}

inline fn isAsciiWs(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == 0x0B or b == 0x0C;
}

inline fn isAsciiPunct(b: u8) bool {
    return !isAsciiWs(b) and !isAsciiLetter(b) and !isAsciiDigit(b);
}

fn scanLettersEnd(text: []const u8, start_end: usize) usize {
    var end = start_end;
    while (end < text.len) {
        const b = text[end];
        if (b < 0x80) {
            if (!isAsciiLetter(b)) break;
            end += 1;
        } else {
            const ch = decodeCharAt(text, end);
            if (!isLetterCp(ch)) break;
            end += ch.len;
        }
    }
    return end;
}

fn scanDigitsEnd(text: []const u8, start_end: usize, max_digit_run: usize) usize {
    var end = start_end;
    var count: usize = 1;
    while (end < text.len and (max_digit_run == 0 or count < max_digit_run)) {
        const b = text[end];
        if (b < 0x80) {
            if (!isAsciiDigit(b)) break;
            end += 1;
        } else {
            const ch = decodeCharAt(text, end);
            if (!isDigitCp(ch.cp)) break;
            end += ch.len;
        }
        count += 1;
    }
    return end;
}

fn scanPunctEnd(text: []const u8, start_end: usize) usize {
    var end = start_end;
    while (end < text.len) {
        const b = text[end];
        if (b < 0x80) {
            if (!isAsciiPunct(b)) break;
            end += 1;
        } else {
            const ch = decodeCharAt(text, end);
            if (isWhitespaceCp(ch.cp) or isLetterCp(ch) or isDigitCp(ch.cp)) break;
            end += ch.len;
        }
    }
    return end;
}

fn scanWordEnd(text: []const u8, start_end: usize, include_marks: bool) usize {
    var end = start_end;
    while (end < text.len) {
        const b = text[end];
        if (b < 0x80) {
            if (!isAsciiLetter(b)) break;
            end += 1;
        } else {
            const ch = decodeCharAt(text, end);
            if (!isWordChar(ch, include_marks)) break;
            end += ch.len;
        }
    }
    return end;
}

fn scanCl100kPunctEnd(text: []const u8, start_end: usize, include_marks: bool) usize {
    var end = start_end;
    while (end < text.len) {
        const b = text[end];
        if (b < 0x80) {
            if (!isAsciiPunct(b)) break;
            end += 1;
        } else {
            const ch = decodeCharAt(text, end);
            if (!isPunctChar(ch, include_marks)) break;
            end += ch.len;
        }
    }
    while (end < text.len and (text[end] == '\r' or text[end] == '\n')) {
        end += 1;
    }
    return end;
}

pub fn nextPreTokenEnd(text: []const u8, start: usize, cfg: PreTokenizerConfig) usize {
    if (cfg.cl100k_regex) return nextPreTokenEndCl100k(text, start, cfg);
    return nextPreTokenEndGpt2(text, start, cfg);
}

fn nextPreTokenEndCl100k(text: []const u8, start: usize, cfg: PreTokenizerConfig) usize {
    std.debug.assert(start < text.len);
    const b0 = text[start];

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (b0 == '\'') {
        const contr_len = matchContractionLen(text, start);
        if (contr_len > 0) return start + contr_len;
    }

    const first: DecodedChar = if (b0 < 0x80)
        .{ .cp = b0, .len = 1, .valid_utf8 = true }
    else
        decodeCharAt(text, start);

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ (or \p{L}+ when !cfg.include_marks)
    if (isWordChar(first, cfg.include_marks)) {
        return scanWordEnd(text, start + first.len, cfg.include_marks);
    }
    if (first.cp != '\r' and first.cp != '\n' and !isDigitCp(first.cp)) {
        const after_first = start + first.len;
        if (after_first < text.len) {
            const b1 = text[after_first];
            if (b1 < 0x80) {
                if (isAsciiLetter(b1)) {
                    return scanWordEnd(text, after_first + 1, cfg.include_marks);
                }
            } else {
                const second = decodeCharAt(text, after_first);
                if (isWordChar(second, cfg.include_marks)) {
                    return scanWordEnd(text, after_first + second.len, cfg.include_marks);
                }
            }
        }
    }

    // 3. \p{N} | \p{N}{1,max_digit_run} | \p{N}+
    if (isDigitCp(first.cp)) {
        if (cfg.individual_digits) return start + first.len;
        return scanDigitsEnd(text, start + first.len, cfg.max_digit_run);
    }

    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* (or [^\s\p{L}\p{N}]+ when !cfg.include_marks)
    if (b0 == ' ') {
        const after_space = start + 1;
        if (after_space < text.len) {
            const b1 = text[after_space];
            if (b1 < 0x80) {
                if (isAsciiPunct(b1)) {
                    return scanCl100kPunctEnd(text, after_space + 1, cfg.include_marks);
                }
            } else {
                const second = decodeCharAt(text, after_space);
                if (isPunctChar(second, cfg.include_marks)) {
                    return scanCl100kPunctEnd(text, after_space + second.len, cfg.include_marks);
                }
            }
        }
    } else if (isPunctChar(first, cfg.include_marks)) {
        return scanCl100kPunctEnd(text, start + first.len, cfg.include_marks);
    }

    // 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+
    var end = start + first.len;
    var last_ws_start = start;
    var last_newline_end: usize = if (first.cp == '\r' or first.cp == '\n') end else 0;
    while (end < text.len) {
        const b = text[end];
        if (b < 0x80) {
            if (!isAsciiWs(b)) break;
            last_ws_start = end;
            end += 1;
            if (b == '\r' or b == '\n') last_newline_end = end;
        } else {
            const ch = decodeCharAt(text, end);
            if (!isWhitespaceCp(ch.cp)) break;
            last_ws_start = end;
            end += ch.len;
        }
    }

    // 5. \s*[\r\n]+
    if (last_newline_end > 0) {
        return last_newline_end;
    }

    // 6. \s+(?!\S)
    if (end < text.len and last_ws_start > start) {
        return last_ws_start;
    }

    // 6 (at EOF) / 7. \s+
    return end;
}

fn nextPreTokenEndGpt2(text: []const u8, start: usize, cfg: PreTokenizerConfig) usize {
    std.debug.assert(start < text.len);

    const b0 = text[start];
    // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd
    if (b0 == '\'') {
        const contr_len = matchContractionLen(text, start);
        if (contr_len > 0) return start + contr_len;
    }

    // 2. Single ASCII space optionally attaching to letters, digits, or punctuation.
    if (b0 == ' ') {
        const after_space = start + 1;
        if (after_space < text.len) {
            const b1 = text[after_space];
            if (b1 < 0x80) {
                if (isAsciiLetter(b1)) return scanLettersEnd(text, after_space + 1);
                if (isAsciiDigit(b1)) {
                    if (cfg.individual_digits) return after_space;
                    return scanDigitsEnd(text, after_space + 1, cfg.max_digit_run);
                }
                if (!isAsciiWs(b1)) return scanPunctEnd(text, after_space + 1);
            } else {
                const next = decodeCharAt(text, after_space);
                if (isLetterCp(next)) return scanLettersEnd(text, after_space + next.len);
                if (isDigitCp(next.cp)) {
                    if (cfg.individual_digits) return after_space;
                    return scanDigitsEnd(text, after_space + next.len, cfg.max_digit_run);
                }
                if (!isWhitespaceCp(next.cp)) return scanPunctEnd(text, after_space + next.len);
            }
        } else {
            return after_space;
        }
    }

    if (b0 < 0x80) {
        if (isAsciiLetter(b0)) return scanLettersEnd(text, start + 1);
        if (isAsciiDigit(b0)) {
            if (cfg.individual_digits) return start + 1;
            return scanDigitsEnd(text, start + 1, cfg.max_digit_run);
        }
        if (!isAsciiWs(b0)) return scanPunctEnd(text, start + 1);
    } else {
        const first = decodeCharAt(text, start);
        if (isLetterCp(first)) return scanLettersEnd(text, start + first.len);
        if (isDigitCp(first.cp)) {
            if (cfg.individual_digits) return start + first.len;
            return scanDigitsEnd(text, start + first.len, cfg.max_digit_run);
        }
        if (!isWhitespaceCp(first.cp)) return scanPunctEnd(text, start + first.len);
    }

    // 6. Whitespace run: \s+(?!\S)|\s+
    const first_len: usize = if (b0 < 0x80) 1 else decodeCharAt(text, start).len;
    var end = start + first_len;
    var last_ws_start = start;
    while (end < text.len) {
        const b = text[end];
        if (b < 0x80) {
            if (!isAsciiWs(b)) break;
            last_ws_start = end;
            end += 1;
        } else {
            const ch = decodeCharAt(text, end);
            if (!isWhitespaceCp(ch.cp)) break;
            last_ws_start = end;
            end += ch.len;
        }
    }
    // Preserve final ASCII space before a non-whitespace token so it attaches to the next pre-token.
    if (end < text.len and last_ws_start > start and text[last_ws_start] == ' ') {
        return last_ws_start;
    }
    return end;
}

/// Pure-Zig Hugging Face `tokenizer.json` byte-level BPE tokenizer.
pub const BpeTokenizer = struct {
    allocator: std.mem.Allocator,
    piece_slab: []u8,
    pieces: [][]u8,
    piece_to_id: std.StringHashMapUnmanaged(u32),
    is_special: []bool,
    is_added: []bool,
    byte_token_ids: [256]?u32,
    merges: std.AutoHashMap(u64, MergeTarget),
    added_tokens: []AddedToken,
    added_buckets: [256]AddedBucket,
    specials: SpecialTokens,
    pre_tokenizer: PreTokenizerConfig,
    shared_cache: *EncodeWordCache,

    pub const LoadError = BpeLoadError || std.mem.Allocator.Error;

    pub fn initFromJsonBytes(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
    ) LoadError!BpeTokenizer {
        return initFromJsonBytesWithSpecials(allocator, json_bytes, .{});
    }

    pub fn initFromJsonBytesWithSpecials(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
        special_override: SpecialTokens,
    ) LoadError!BpeTokenizer {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidJson,
        };
        defer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidFormat,
        };

        const model_val = root.get("model") orelse return error.InvalidFormat;
        const model_obj = switch (model_val) {
            .object => |o| o,
            else => return error.InvalidFormat,
        };

        // Strictly require model.type == "BPE".
        const type_val = model_obj.get("type") orelse return error.UnsupportedTokenizerModel;
        const type_str = switch (type_val) {
            .string => |s| s,
            else => return error.UnsupportedTokenizerModel,
        };
        if (!std.mem.eql(u8, type_str, "BPE")) return error.UnsupportedTokenizerModel;

        const vocab_val = model_obj.get("vocab") orelse return error.InvalidVocabulary;
        const vocab_obj = switch (vocab_val) {
            .object => |o| o,
            else => return error.InvalidVocabulary,
        };
        if (vocab_obj.count() == 0) return error.EmptyVocabulary;

        // First pass: determine vocabulary size and total piece byte slab size.
        var max_id: u32 = 0;
        var has_any_id = false;
        var total_piece_bytes: usize = 0;
        {
            var vit = vocab_obj.iterator();
            while (vit.next()) |kv| {
                if (kv.key_ptr.*.len == 0) return error.EmptyTokenPiece;
                const id = jsonIntToU32(kv.value_ptr.*) orelse return error.InvalidVocabulary;
                if (!has_any_id or id > max_id) max_id = id;
                has_any_id = true;
                total_piece_bytes += kv.key_ptr.*.len;
            }
        }

        const added_arr_opt: ?[]const std.json.Value = blk: {
            const added_val = root.get("added_tokens") orelse break :blk null;
            break :blk switch (added_val) {
                .array => |a| a.items,
                .null => null,
                else => return error.InvalidAddedToken,
            };
        };

        if (added_arr_opt) |added_items| {
            for (added_items) |item| {
                const aobj = switch (item) {
                    .object => |o| o,
                    else => return error.InvalidAddedToken,
                };
                const id = jsonIntToU32(aobj.get("id") orelse return error.InvalidAddedToken) orelse return error.InvalidAddedToken;
                const content_val = aobj.get("content") orelse return error.InvalidAddedToken;
                const content = switch (content_val) {
                    .string => |s| s,
                    else => return error.InvalidAddedToken,
                };
                if (content.len == 0) return error.EmptyTokenPiece;
                if (!has_any_id or id > max_id) max_id = id;
                has_any_id = true;
                total_piece_bytes += content.len;
            }
        }

        if (!has_any_id) return error.EmptyVocabulary;
        const vocab_size_u64 = @as(u64, max_id) + 1;
        const vocab_size = std.math.cast(usize, vocab_size_u64) orelse return error.InvalidVocabulary;

        const piece_slab = try allocator.alloc(u8, total_piece_bytes);
        errdefer allocator.free(piece_slab);
        var slab_cursor: usize = 0;

        const pieces = try allocator.alloc([]u8, vocab_size);
        errdefer allocator.free(pieces);
        @memset(pieces, &.{});

        const is_special = try allocator.alloc(bool, vocab_size);
        errdefer allocator.free(is_special);
        @memset(is_special, false);

        const is_added = try allocator.alloc(bool, vocab_size);
        errdefer allocator.free(is_added);
        @memset(is_added, false);

        var piece_to_id: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer piece_to_id.deinit(allocator);
        try piece_to_id.ensureTotalCapacity(allocator, @intCast(vocab_size));

        // Populate base vocab into the single contiguous `piece_slab` (1 alloc vs 248K allocs).
        {
            var vit = vocab_obj.iterator();
            while (vit.next()) |kv| {
                const piece = kv.key_ptr.*;
                const id = jsonIntToU32(kv.value_ptr.*).?;
                if (pieces[id].len != 0) return error.DuplicateToken;
                const dst = piece_slab[slab_cursor .. slab_cursor + piece.len];
                @memcpy(dst, piece);
                slab_cursor += piece.len;
                pieces[id] = dst;
                const gop = piece_to_id.getOrPutAssumeCapacity(dst);
                if (gop.found_existing) return error.DuplicateToken;
                gop.value_ptr.* = id;
            }
        }

        // Populate added_tokens.
        var added_list: std.ArrayList(AddedToken) = .empty;
        errdefer added_list.deinit(allocator);

        if (added_arr_opt) |added_items| {
            for (added_items) |item| {
                const aobj = item.object;
                const id = jsonIntToU32(aobj.get("id").?).?;
                const content = aobj.get("content").?.string;
                const special: bool = if (aobj.get("special")) |sv| switch (sv) {
                    .bool => |b| b,
                    else => return error.InvalidAddedToken,
                } else false;

                if (pieces[id].len != 0) {
                    if (!std.mem.eql(u8, pieces[id], content)) return error.DuplicateToken;
                } else {
                    const dst = piece_slab[slab_cursor .. slab_cursor + content.len];
                    @memcpy(dst, content);
                    slab_cursor += content.len;
                    pieces[id] = dst;
                    const gop = try piece_to_id.getOrPut(allocator, dst);
                    if (gop.found_existing and gop.value_ptr.* != id) return error.DuplicateToken;
                    gop.value_ptr.* = id;
                }

                if (special) is_special[id] = true;
                if (!is_added[id]) {
                    is_added[id] = true;
                    try added_list.append(allocator, .{
                        .id = id,
                        .content = pieces[id],
                        .special = special,
                    });
                }
            }
        }

        // Verify contiguous 0..vocab_size-1 vocabulary with no missing IDs.
        for (pieces) |p| {
            if (p.len == 0) return error.InvalidVocabulary;
        }

        // Sort added tokens by first byte then longest-first and build 256-entry dispatch buckets.
        const added_tokens = try added_list.toOwnedSlice(allocator);
        errdefer allocator.free(added_tokens);
        std.mem.sort(AddedToken, added_tokens, {}, addedTokenBucketOrder);

        var added_buckets: [256]AddedBucket = @splat(.{});
        var b_idx: usize = 0;
        while (b_idx < added_tokens.len) {
            const fb = added_tokens[b_idx].content[0];
            const start = b_idx;
            while (b_idx < added_tokens.len and added_tokens[b_idx].content[0] == fb) : (b_idx += 1) {}
            added_buckets[fb] = .{
                .start = @intCast(start),
                .len = @intCast(b_idx - start),
            };
        }

        // Build fast 256-byte single-byte token lookup table.
        var byte_token_ids: [256]?u32 = @splat(null);
        for (0..256) |b| {
            var utf8_buf: [4]u8 = undefined;
            const s = byteToUtf8(@intCast(b), &utf8_buf);
            byte_token_ids[b] = piece_to_id.get(s);
        }

        // Parse BPE merges (supporting both "a b" string format and ["a", "b"] array format).
        var merges = std.AutoHashMap(u64, MergeTarget).init(allocator);
        errdefer merges.deinit();

        if (model_obj.get("merges")) |merges_val| {
            const merges_arr = switch (merges_val) {
                .array => |a| a,
                .null => null,
                else => return error.InvalidMerge,
            };
            if (merges_arr) |arr| {
                try merges.ensureTotalCapacity(@intCast(arr.items.len));
                var concat_buf: std.ArrayList(u8) = .empty;
                defer concat_buf.deinit(allocator);

                for (arr.items, 0..) |entry, rank_usize| {
                    var left_str: []const u8 = undefined;
                    var right_str: []const u8 = undefined;

                    switch (entry) {
                        .string => |line| {
                            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return error.InvalidMerge;
                            if (sp == 0 or sp + 1 >= line.len) return error.InvalidMerge;
                            if (std.mem.indexOfScalarPos(u8, line, sp + 1, ' ') != null) return error.InvalidMerge;
                            left_str = line[0..sp];
                            right_str = line[sp + 1 ..];
                        },
                        .array => |pair| {
                            if (pair.items.len != 2) return error.InvalidMerge;
                            left_str = switch (pair.items[0]) {
                                .string => |s| s,
                                else => return error.InvalidMerge,
                            };
                            right_str = switch (pair.items[1]) {
                                .string => |s| s,
                                else => return error.InvalidMerge,
                            };
                            if (left_str.len == 0 or right_str.len == 0) return error.InvalidMerge;
                        },
                        else => return error.InvalidMerge,
                    }

                    const left_id = piece_to_id.get(left_str) orelse continue;
                    const right_id = piece_to_id.get(right_str) orelse continue;

                    concat_buf.clearRetainingCapacity();
                    try concat_buf.appendSlice(allocator, left_str);
                    try concat_buf.appendSlice(allocator, right_str);
                    const merged_id = piece_to_id.get(concat_buf.items) orelse continue;

                    const key = packPair(left_id, right_id);
                    const gop = try merges.getOrPut(key);
                    if (!gop.found_existing) {
                        gop.value_ptr.* = .{
                            .rank = @intCast(rank_usize),
                            .merged_id = merged_id,
                        };
                    }
                }
            }
        }

        // Inspect pre_tokenizer metadata if present.
        var pre_cfg = PreTokenizerConfig{};
        if (root.get("pre_tokenizer")) |pt_val| {
            inspectPreTokenizer(pt_val, &pre_cfg);
        }

        // Detect bos/eos/pad special tokens and apply explicit overrides.
        var specials = try detectSpecialTokens(root, &piece_to_id, vocab_size);
        if (special_override.bos_id) |id| {
            if (id >= vocab_size) return error.InvalidSpecialTokenId;
            specials.bos_id = id;
        }
        if (special_override.eos_id) |id| {
            if (id >= vocab_size) return error.InvalidSpecialTokenId;
            specials.eos_id = id;
        }
        if (special_override.pad_id) |id| {
            if (id >= vocab_size) return error.InvalidSpecialTokenId;
            specials.pad_id = id;
        }

        if (specials.bos_id) |id| is_special[id] = true;
        if (specials.eos_id) |id| is_special[id] = true;
        if (specials.pad_id) |id| is_special[id] = true;

        const shared_cache = try allocator.create(EncodeWordCache);
        errdefer allocator.destroy(shared_cache);
        shared_cache.* = .{};

        return .{
            .allocator = allocator,
            .piece_slab = piece_slab,
            .pieces = pieces,
            .piece_to_id = piece_to_id,
            .is_special = is_special,
            .is_added = is_added,
            .byte_token_ids = byte_token_ids,
            .merges = merges,
            .added_tokens = added_tokens,
            .added_buckets = added_buckets,
            .specials = specials,
            .pre_tokenizer = pre_cfg,
            .shared_cache = shared_cache,
        };
    }

    pub fn openFile(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
    ) (LoadError || std.Io.Dir.ReadFileAllocError)!BpeTokenizer {
        return openFileWithSpecials(allocator, dir, io, sub_path, .{});
    }

    pub fn openFileWithSpecials(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
        special_override: SpecialTokens,
    ) (LoadError || std.Io.Dir.ReadFileAllocError)!BpeTokenizer {
        const bytes = try dir.readFileAlloc(io, sub_path, allocator, .unlimited);
        defer allocator.free(bytes);
        return initFromJsonBytesWithSpecials(allocator, bytes, special_override);
    }

    pub fn deinit(self: *BpeTokenizer) void {
        self.shared_cache.deinit(self.allocator);
        self.allocator.destroy(self.shared_cache);
        self.merges.deinit();
        self.piece_to_id.deinit(self.allocator);
        self.allocator.free(self.added_tokens);
        self.allocator.free(self.is_added);
        self.allocator.free(self.is_special);
        self.allocator.free(self.pieces);
        self.allocator.free(self.piece_slab);
        self.piece_slab = &.{};
        self.pieces = &.{};
        self.is_special = &.{};
        self.is_added = &.{};
        self.added_tokens = &.{};
        self.added_buckets = @splat(.{});
    }

    pub fn vocabSize(self: *const BpeTokenizer) u32 {
        return @intCast(self.pieces.len);
    }

    pub fn mergeCount(self: *const BpeTokenizer) usize {
        return self.merges.count();
    }

    pub fn bosId(self: *const BpeTokenizer) ?u32 {
        return self.specials.bos_id;
    }

    pub fn eosId(self: *const BpeTokenizer) ?u32 {
        return self.specials.eos_id;
    }

    pub fn padId(self: *const BpeTokenizer) ?u32 {
        return self.specials.pad_id;
    }

    pub fn isSpecialId(self: *const BpeTokenizer, id: u32) bool {
        if (id >= self.is_special.len) return false;
        return self.is_special[id];
    }

    /// Looks up the exact token ID for an added token or literal vocabulary piece in O(1).
    pub fn lookupTokenId(self: *const BpeTokenizer, text: []const u8) ?u32 {
        if (text.len == 0) return null;
        const bucket = self.added_buckets[text[0]];
        if (bucket.len > 0) {
            for (self.added_tokens[bucket.start .. bucket.start + bucket.len]) |tok| {
                if (std.mem.eql(u8, tok.content, text)) return tok.id;
            }
        }
        return self.piece_to_id.get(text);
    }

    pub fn tokenPiece(self: *const BpeTokenizer, id: u32) TokenizerError![]const u8 {
        if (id >= self.pieces.len) return error.TokenIdOutOfRange;
        return self.pieces[id];
    }

    pub fn encode(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        return self.encodeWithOptions(allocator, text, .{});
    }

    pub fn encodeWithOptions(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: EncodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        if (text.len >= 32) {
            try ids.ensureTotalCapacity(allocator, text.len / 4 + 16);
        }

        var work: std.ArrayList(u32) = .empty;
        defer work.deinit(allocator);

        if (opts.add_bos) {
            const bos = self.specials.bos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, bos);
        }

        try self.encodeWithAddedTokens(allocator, text, &ids, &work, self.shared_cache);

        if (opts.add_eos) {
            const eos = self.specials.eos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, eos);
        }

        return ids.toOwnedSlice(allocator);
    }

    /// Reference uncached encoder bypassing the per-call word cache (used for parity & speedup tests).
    pub fn encodeUncached(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);

        var work: std.ArrayList(u32) = .empty;
        defer work.deinit(allocator);

        try self.encodeWithAddedTokens(allocator, text, &ids, &work, null);
        return ids.toOwnedSlice(allocator);
    }

    /// Encodes `text` strictly through byte-level BPE without matching any special
    /// or added control tokens.
    pub fn encodeNoSpecial(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        if (text.len >= 32) {
            try ids.ensureTotalCapacity(allocator, text.len / 4 + 16);
        }

        var work: std.ArrayList(u32) = .empty;
        defer work.deinit(allocator);

        try self.encodePlainSegment(allocator, text, &ids, &work, self.shared_cache);
        return ids.toOwnedSlice(allocator);
    }

    /// Encodes `text` using byte-origin provenance `spans`. Only `.template` spans are
    /// scanned for `added_tokens` (true special-token boundaries); all non-special bytes
    /// across `.template`, `.input`, and `.assistant` spans are coalesced into contiguous
    /// `encodePlainSegment` runs so cross-boundary BPE merges (e.g. `<function=read`,
    /// `.\n`, `path>`, JSON `"key"`) stay bit-exact while `.input`/`.assistant` bytes
    /// can never activate special/added control tokens.
    pub fn encodeWithSpans(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        spans: []const PromptSpan,
        opts: EncodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        if (spans.len == 0) {
            return self.encodeWithOptions(allocator, text, opts);
        }

        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);
        if (text.len >= 32) {
            try ids.ensureTotalCapacity(allocator, text.len / 4 + 16);
        }

        var work: std.ArrayList(u32) = .empty;
        defer work.deinit(allocator);

        const cache_ptr: ?*EncodeWordCache = self.shared_cache;

        if (opts.add_bos) {
            const bos = self.specials.bos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, bos);
        }

        var plain_start: ?usize = null;
        var plain_end: usize = 0;

        var idx: usize = 0;
        while (idx < spans.len) {
            const first = spans[idx];
            if (first.start > text.len or first.len > text.len - first.start) {
                return error.UnknownToken;
            }
            idx += 1;
            if (first.len == 0) continue;

            if (plain_start) |ps| {
                if (first.start != plain_end) {
                    try self.encodePlainSegment(allocator, text[ps..plain_end], &ids, &work, cache_ptr);
                    plain_start = null;
                }
            }

            if (first.origin != .template or self.added_tokens.len == 0) {
                if (plain_start == null) {
                    plain_start = first.start;
                }
                plain_end = first.start + first.len;
                continue;
            }

            // Coalesce contiguous `.template` spans so added tokens emitted across
            // adjacent template writes still match cleanly without crossing `.input`/`.assistant`.
            const tmpl_start = first.start;
            var tmpl_end = first.start + first.len;
            while (idx < spans.len) {
                const next = spans[idx];
                if (next.start > text.len or next.len > text.len - next.start) {
                    return error.UnknownToken;
                }
                if (next.origin != .template or next.start != tmpl_end) break;
                tmpl_end += next.len;
                idx += 1;
            }

            var scan: usize = tmpl_start;
            while (scan < tmpl_end) {
                const bucket = self.added_buckets[text[scan]];
                var matched: ?AddedToken = null;
                if (bucket.len > 0) {
                    const rem = text[scan..tmpl_end];
                    for (self.added_tokens[bucket.start .. bucket.start + bucket.len]) |tok| {
                        if (rem.len >= tok.content.len and std.mem.eql(u8, rem[1..tok.content.len], tok.content[1..])) {
                            matched = tok;
                            break;
                        }
                    }
                }
                if (matched) |tok| {
                    if (plain_start) |ps| {
                        if (scan > ps) {
                            try self.encodePlainSegment(allocator, text[ps..scan], &ids, &work, cache_ptr);
                        }
                        plain_start = null;
                    }
                    try ids.append(allocator, tok.id);
                    scan += tok.content.len;
                } else {
                    if (plain_start == null) {
                        plain_start = scan;
                    }
                    scan += 1;
                    plain_end = scan;
                }
            }
        }

        if (plain_start) |ps| {
            if (plain_end > ps) {
                try self.encodePlainSegment(allocator, text[ps..plain_end], &ids, &work, cache_ptr);
            }
        }

        if (opts.add_eos) {
            const eos = self.specials.eos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, eos);
        }

        return ids.toOwnedSlice(allocator);
    }

    fn encodeWithAddedTokens(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        ids: *std.ArrayList(u32),
        work: *std.ArrayList(u32),
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        if (self.added_tokens.len == 0) {
            try self.encodePlainSegment(allocator, text, ids, work, word_cache);
            return;
        }
        var seg_start: usize = 0;
        var scan: usize = 0;
        while (scan < text.len) {
            const bucket = self.added_buckets[text[scan]];
            if (bucket.len == 0) {
                scan += 1;
                continue;
            }
            const rem = text[scan..];
            var matched: ?AddedToken = null;
            for (self.added_tokens[bucket.start .. bucket.start + bucket.len]) |tok| {
                if (rem.len >= tok.content.len and std.mem.eql(u8, rem[1..tok.content.len], tok.content[1..])) {
                    matched = tok;
                    break;
                }
            }
            if (matched) |tok| {
                if (scan > seg_start) {
                    try self.encodePlainSegment(allocator, text[seg_start..scan], ids, work, word_cache);
                }
                try ids.append(allocator, tok.id);
                scan += tok.content.len;
                seg_start = scan;
            } else {
                scan += 1;
            }
        }
        if (seg_start < text.len) {
            try self.encodePlainSegment(allocator, text[seg_start..], ids, work, word_cache);
        }
    }

    fn encodePlainSegment(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        segment: []const u8,
        out_ids: *std.ArrayList(u32),
        work: *std.ArrayList(u32),
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        var pos: usize = 0;
        while (pos < segment.len) {
            const end = nextPreTokenEnd(segment, pos, self.pre_tokenizer);
            try self.encodePreToken(allocator, segment[pos..end], out_ids, work, word_cache);
            pos = end;
        }
    }

    fn encodePreToken(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        out_ids: *std.ArrayList(u32),
        work: *std.ArrayList(u32),
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        if (chunk.len == 1) {
            const byte_id = self.byte_token_ids[chunk[0]] orelse return error.UnknownToken;
            try out_ids.append(allocator, byte_id);
            return;
        }

        if (word_cache) |wc| {
            if (try wc.lookupAndAppend(chunk, allocator, out_ids)) {
                return;
            }
        }

        if (chunk.len <= 32) {
            try self.encodePreTokenShort(allocator, chunk, out_ids, word_cache);
            return;
        }

        try self.encodePreTokenLong(allocator, chunk, out_ids, work, word_cache);
    }

    /// Fast zero-alloc stack BPE merge loop for short pre-tokens (`2 <= chunk.len <= 32`).
    /// Caches adjacent pair merge ranks and only re-queries `self.merges` at modified merge boundaries.
    fn encodePreTokenShort(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        out_ids: *std.ArrayList(u32),
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        const NO_MERGE: u32 = std.math.maxInt(u32);
        var toks: [32]u32 = undefined;
        var ranks: [32]u32 = undefined;
        var merged_ids: [32]u32 = undefined;
        var len: usize = chunk.len;

        for (chunk, 0..) |b, i| {
            toks[i] = self.byte_token_ids[b] orelse return error.UnknownToken;
        }

        for (0..len - 1) |i| {
            if (self.merges.get(packPair(toks[i], toks[i + 1]))) |target| {
                ranks[i] = target.rank;
                merged_ids[i] = target.merged_id;
            } else {
                ranks[i] = NO_MERGE;
            }
        }

        while (len > 1) {
            var best_rank: u32 = NO_MERGE;
            var best_pos: usize = 0;
            for (0..len - 1) |i| {
                if (ranks[i] < best_rank) {
                    best_rank = ranks[i];
                    best_pos = i;
                }
            }
            if (best_rank == NO_MERGE) break;

            const best_left = toks[best_pos];
            const best_right = toks[best_pos + 1];
            const best_merged = merged_ids[best_pos];

            var read_idx: usize = 0;
            var write_idx: usize = 0;
            var merged_mask: u32 = 0;
            while (read_idx < len) {
                if (read_idx + 1 < len and
                    toks[read_idx] == best_left and
                    toks[read_idx + 1] == best_right)
                {
                    toks[write_idx] = best_merged;
                    merged_mask |= (@as(u32, 1) << @intCast(write_idx));
                    write_idx += 1;
                    read_idx += 2;
                } else {
                    toks[write_idx] = toks[read_idx];
                    if (read_idx + 1 < len) {
                        ranks[write_idx] = ranks[read_idx];
                        merged_ids[write_idx] = merged_ids[read_idx];
                    }
                    write_idx += 1;
                    read_idx += 1;
                }
            }
            len = write_idx;

            if (len > 1) {
                for (0..len - 1) |j| {
                    const touch: u32 = (@as(u32, 1) << @intCast(j)) | (@as(u32, 1) << @intCast(j + 1));
                    if ((merged_mask & touch) != 0) {
                        if (self.merges.get(packPair(toks[j], toks[j + 1]))) |target| {
                            ranks[j] = target.rank;
                            merged_ids[j] = target.merged_id;
                        } else {
                            ranks[j] = NO_MERGE;
                        }
                    }
                }
            }
        }

        const result = toks[0..len];
        try out_ids.appendSlice(allocator, result);
        if (word_cache) |wc| {
            wc.insert(self.allocator, chunk, result);
        }
    }

    const HeapPair = struct {
        rank: u32,
        pos: u32,
        merged_id: u32,
    };

    inline fn heapPairLess(a: HeapPair, b: HeapPair) bool {
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.pos < b.pos;
    }

    fn heapPush(heap: *std.ArrayList(HeapPair), allocator: std.mem.Allocator, item: HeapPair) std.mem.Allocator.Error!void {
        try heap.append(allocator, item);
        var i = heap.items.len - 1;
        while (i > 0) {
            const parent = (i - 1) >> 1;
            if (!heapPairLess(item, heap.items[parent])) break;
            heap.items[i] = heap.items[parent];
            i = parent;
        }
        heap.items[i] = item;
    }

    fn heapPop(heap: *std.ArrayList(HeapPair)) HeapPair {
        const top = heap.items[0];
        const last = heap.pop().?;
        const n = heap.items.len;
        if (n > 0) {
            var i: usize = 0;
            while (true) {
                const left = (i << 1) + 1;
                if (left >= n) break;
                const right = left + 1;
                var smallest = left;
                if (right < n and heapPairLess(heap.items[right], heap.items[left])) {
                    smallest = right;
                }
                if (!heapPairLess(heap.items[smallest], last)) break;
                heap.items[i] = heap.items[smallest];
                i = smallest;
            }
            heap.items[i] = last;
        }
        return top;
    }

    /// `O(L log L)` doubly-linked list + min-heap BPE merge loop for long pre-tokens (`chunk.len > 32`).
    /// Batch-pops all same-rank entries left-to-right before pushing newly formed neighbor pairs so
    /// merge order stays 100% bit-exact even on arbitrary non-monotonic synthetic merge tables.
    fn encodePreTokenLong(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        chunk: []const u8,
        out_ids: *std.ArrayList(u32),
        work: *std.ArrayList(u32),
        word_cache: ?*EncodeWordCache,
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        const NONE: u32 = std.math.maxInt(u32);
        const n = chunk.len;

        const Node = struct {
            tok: u32,
            prev: u32,
            next: u32,
            alive: bool,
        };
        const nodes = try allocator.alloc(Node, n);
        defer allocator.free(nodes);

        for (chunk, 0..) |b, i| {
            const byte_id = self.byte_token_ids[b] orelse return error.UnknownToken;
            nodes[i] = .{
                .tok = byte_id,
                .prev = if (i == 0) NONE else @intCast(i - 1),
                .next = if (i + 1 < n) @intCast(i + 1) else NONE,
                .alive = true,
            };
        }

        var heap: std.ArrayList(HeapPair) = .empty;
        defer heap.deinit(allocator);
        try heap.ensureTotalCapacity(allocator, n);

        for (0..n - 1) |i| {
            if (self.merges.get(packPair(nodes[i].tok, nodes[i + 1].tok))) |target| {
                try heapPush(&heap, allocator, .{
                    .rank = target.rank,
                    .pos = @intCast(i),
                    .merged_id = target.merged_id,
                });
            }
        }

        var batch_merged: std.ArrayList(u32) = .empty;
        defer batch_merged.deinit(allocator);

        while (heap.items.len > 0) {
            const first = heapPop(&heap);
            const p0 = first.pos;
            if (!nodes[p0].alive) continue;
            const q0 = nodes[p0].next;
            if (q0 == NONE or !nodes[q0].alive) continue;

            const cur_target = self.merges.get(packPair(nodes[p0].tok, nodes[q0].tok)) orelse continue;
            if (cur_target.rank != first.rank) continue;

            const best_rank = first.rank;
            const best_left = nodes[p0].tok;
            const best_right = nodes[q0].tok;
            const best_merged = cur_target.merged_id;

            batch_merged.clearRetainingCapacity();

            // Merge first occurrence.
            nodes[p0].tok = best_merged;
            const after0 = nodes[q0].next;
            nodes[p0].next = after0;
            if (after0 != NONE) nodes[after0].prev = p0;
            nodes[q0].alive = false;
            try batch_merged.append(allocator, p0);

            // Merge all remaining non-overlapping occurrences of the same rank in strict left-to-right order.
            while (heap.items.len > 0 and heap.items[0].rank == best_rank) {
                const entry = heapPop(&heap);
                const p = entry.pos;
                if (!nodes[p].alive) continue;
                const q = nodes[p].next;
                if (q == NONE or !nodes[q].alive) continue;
                if (nodes[p].tok != best_left or nodes[q].tok != best_right) continue;

                nodes[p].tok = best_merged;
                const after = nodes[q].next;
                nodes[p].next = after;
                if (after != NONE) nodes[after].prev = p;
                nodes[q].alive = false;
                try batch_merged.append(allocator, p);
            }

            // Push newly created neighbor pairs after the entire same-rank batch has merged.
            for (batch_merged.items) |p| {
                const lp = nodes[p].prev;
                if (lp != NONE and nodes[lp].alive) {
                    if (self.merges.get(packPair(nodes[lp].tok, nodes[p].tok))) |target| {
                        try heapPush(&heap, allocator, .{
                            .rank = target.rank,
                            .pos = lp,
                            .merged_id = target.merged_id,
                        });
                    }
                }
                const rp = nodes[p].next;
                if (rp != NONE and nodes[rp].alive) {
                    if (self.merges.get(packPair(nodes[p].tok, nodes[rp].tok))) |target| {
                        try heapPush(&heap, allocator, .{
                            .rank = target.rank,
                            .pos = p,
                            .merged_id = target.merged_id,
                        });
                    }
                }
            }
        }

        work.clearRetainingCapacity();
        var cur: u32 = 0;
        while (cur != NONE) : (cur = nodes[cur].next) {
            try work.append(allocator, nodes[cur].tok);
        }

        try out_ids.appendSlice(allocator, work.items);

        if (word_cache) |wc| {
            wc.insert(self.allocator, chunk, work.items);
        }
    }

    /// Zero-allocation helper decoding a single token ID into a caller-reusable buffer
    /// (preserves special/added token bytes; used by `VocabByteTable.init`).
    pub fn decodeSingleTokenInto(
        self: *const BpeTokenizer,
        id: u32,
        allocator: std.mem.Allocator,
        out: *std.ArrayList(u8),
    ) (TokenizerError || std.mem.Allocator.Error)![]const u8 {
        if (id >= self.pieces.len) return error.TokenIdOutOfRange;
        out.clearRetainingCapacity();
        const piece = self.pieces[id];
        if (self.is_added[id] or self.is_special[id]) {
            try out.appendSlice(allocator, piece);
            return out.items;
        }
        var pos: usize = 0;
        while (pos < piece.len) {
            const dc = decodeCharAt(piece, pos);
            if (dc.valid_utf8) {
                if (unicodeCodepointToByte(dc.cp)) |raw_byte| {
                    try out.append(allocator, raw_byte);
                    pos += dc.len;
                    continue;
                }
            }
            try out.appendSlice(allocator, piece[pos .. pos + dc.len]);
            pos += dc.len;
        }
        return out.items;
    }

    pub fn decode(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        return self.decodeWithOptions(allocator, ids, .{});
    }

    pub fn decodeWithOptions(
        self: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);

        for (ids) |id| {
            if (id >= self.pieces.len) return error.TokenIdOutOfRange;
            if (opts.skip_special_tokens and self.is_special[id]) continue;

            const piece = self.pieces[id];
            if (self.is_added[id] or self.is_special[id]) {
                try out.appendSlice(allocator, piece);
                continue;
            }

            var pos: usize = 0;
            while (pos < piece.len) {
                const dc = decodeCharAt(piece, pos);
                if (dc.valid_utf8) {
                    if (unicodeCodepointToByte(dc.cp)) |raw_byte| {
                        try out.append(allocator, raw_byte);
                        pos += dc.len;
                        continue;
                    }
                }
                try out.appendSlice(allocator, piece[pos .. pos + dc.len]);
                pos += dc.len;
            }
        }

        return out.toOwnedSlice(allocator);
    }
};

fn resolveSpecialField(
    root: std.json.ObjectMap,
    field_name: []const u8,
    id_field_name: []const u8,
    piece_to_id: *const std.StringHashMapUnmanaged(u32),
    vocab_size: usize,
) BpeLoadError!?u32 {
    if (root.get(id_field_name)) |val| {
        if (val != .null) {
            const id = jsonIntToU32(val) orelse return error.InvalidSpecialTokenId;
            if (id >= vocab_size) return error.InvalidSpecialTokenId;
            return id;
        }
    }
    const val = root.get(field_name) orelse return null;
    return switch (val) {
        .null => null,
        .string => |s| piece_to_id.get(s),
        .integer => blk: {
            const id = jsonIntToU32(val) orelse return error.InvalidSpecialTokenId;
            if (id >= vocab_size) return error.InvalidSpecialTokenId;
            break :blk id;
        },
        .object => |obj| blk: {
            if (obj.get("content")) |cv| {
                if (cv == .string) break :blk piece_to_id.get(cv.string);
            }
            break :blk null;
        },
        else => null,
    };
}

fn detectSpecialTokens(
    root: std.json.ObjectMap,
    piece_to_id: *const std.StringHashMapUnmanaged(u32),
    vocab_size: usize,
) BpeLoadError!SpecialTokens {
    var specials = SpecialTokens{
        .bos_id = try resolveSpecialField(root, "bos_token", "bos_token_id", piece_to_id, vocab_size),
        .eos_id = try resolveSpecialField(root, "eos_token", "eos_token_id", piece_to_id, vocab_size),
        .pad_id = try resolveSpecialField(root, "pad_token", "pad_token_id", piece_to_id, vocab_size),
    };

    const bos_candidates = [_][]const u8{
        "<|begin_of_text|>",
        "<s>",
        "<bos>",
        "<|bos|>",
        "<|startoftext|>",
        "<|endoftext|>",
        "<|im_start|>",
    };
    const eos_candidates = [_][]const u8{
        "<|end_of_text|>",
        "<|eot_id|>",
        "</s>",
        "<eos>",
        "<|eos|>",
        "<|endoftext|>",
        "<|im_end|>",
    };
    const pad_candidates = [_][]const u8{
        "<|pad|>",
        "<pad>",
        "[PAD]",
        "<|finetune_right_pad_id|>",
    };

    if (specials.bos_id == null) {
        for (bos_candidates) |name| {
            if (piece_to_id.get(name)) |id| {
                specials.bos_id = id;
                break;
            }
        }
    }
    if (specials.eos_id == null) {
        for (eos_candidates) |name| {
            if (piece_to_id.get(name)) |id| {
                specials.eos_id = id;
                break;
            }
        }
    }
    if (specials.pad_id == null) {
        for (pad_candidates) |name| {
            if (piece_to_id.get(name)) |id| {
                specials.pad_id = id;
                break;
            }
        }
    }

    return specials;
}
