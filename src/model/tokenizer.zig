const std = @import("std");
const bpe_mod = @import("bpe_tokenizer.zig");

pub const BpeTokenizer = bpe_mod.BpeTokenizer;
pub const BpeLoadError = bpe_mod.BpeLoadError;

pub const TokenizerError = error{
    EmptyVocabulary,
    EmptyTokenPiece,
    DuplicateToken,
    InvalidSpecialTokenId,
    DuplicateSpecialTokenId,
    MissingSpecialToken,
    TokenIdOutOfRange,
    UnknownToken,
};

pub const SpecialTokens = struct {
    bos_id: ?u32 = null,
    eos_id: ?u32 = null,
    pad_id: ?u32 = null,
};

pub const EncodeOptions = struct {
    add_bos: bool = false,
    add_eos: bool = false,
};

/// Byte-origin provenance of rendered chat prompt text.
/// Only `.template` bytes are permitted to activate special/added control tokens
/// during span-aware tokenization, blocking prompt-injection from user/tool content.
pub const PromptOrigin = enum {
    template,
    assistant,
    input,
};

/// Contiguous byte range `[start .. start + len)` with uniform origin provenance.
pub const PromptSpan = struct {
    start: usize,
    len: usize,
    origin: PromptOrigin,
};

pub const DecodeOptions = struct {
    skip_special_tokens: bool = true,
};

/// Deterministic byte-level tokenizer:
/// - IDs 0..255 map bijectively to raw bytes 0x00..0xFF.
/// - Explicit special tokens: PAD=256, BOS=257, EOS=258.
pub const ByteTokenizer = struct {
    pub const PAD_ID: u32 = 256;
    pub const BOS_ID: u32 = 257;
    pub const EOS_ID: u32 = 258;
    pub const VOCAB_SIZE: u32 = 259;

    pub fn vocabSize(_: ByteTokenizer) u32 {
        return VOCAB_SIZE;
    }

    pub fn bosId(_: ByteTokenizer) ?u32 {
        return BOS_ID;
    }

    pub fn eosId(_: ByteTokenizer) ?u32 {
        return EOS_ID;
    }

    pub fn padId(_: ByteTokenizer) ?u32 {
        return PAD_ID;
    }

    pub fn isSpecialId(_: ByteTokenizer, id: u32) bool {
        return id >= 256 and id < VOCAB_SIZE;
    }

    pub fn lookupTokenId(_: ByteTokenizer, text: []const u8) ?u32 {
        if (text.len == 1) return @as(u32, text[0]);
        if (std.mem.eql(u8, text, "<pad>")) return PAD_ID;
        if (std.mem.eql(u8, text, "<bos>")) return BOS_ID;
        if (std.mem.eql(u8, text, "<eos>")) return EOS_ID;
        return null;
    }

    pub fn encode(self: ByteTokenizer, allocator: std.mem.Allocator, text: []const u8) std.mem.Allocator.Error![]u32 {
        return self.encodeWithOptions(allocator, text, .{});
    }

    pub fn encodeWithOptions(
        _: ByteTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: EncodeOptions,
    ) std.mem.Allocator.Error![]u32 {
        const extra: usize = @as(usize, @intFromBool(opts.add_bos)) + @as(usize, @intFromBool(opts.add_eos));
        const total = text.len + extra;
        const out = try allocator.alloc(u32, total);
        var idx: usize = 0;
        if (opts.add_bos) {
            out[idx] = BOS_ID;
            idx += 1;
        }
        for (text) |b| {
            out[idx] = @as(u32, b);
            idx += 1;
        }
        if (opts.add_eos) {
            out[idx] = EOS_ID;
            idx += 1;
        }
        return out;
    }

    pub fn decode(
        self: ByteTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        return self.decodeWithOptions(allocator, ids, .{});
    }

    pub fn decodeWithOptions(
        _: ByteTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        var out_len: usize = 0;
        for (ids) |id| {
            if (id >= VOCAB_SIZE) return error.TokenIdOutOfRange;
            if (id < 256) {
                out_len += 1;
            } else if (!opts.skip_special_tokens) {
                out_len += specialTag(id).len;
            }
        }

        const out = try allocator.alloc(u8, out_len);
        var idx: usize = 0;
        for (ids) |id| {
            if (id < 256) {
                out[idx] = @intCast(id);
                idx += 1;
            } else if (!opts.skip_special_tokens) {
                const tag = specialTag(id);
                @memcpy(out[idx .. idx + tag.len], tag);
                idx += tag.len;
            }
        }
        return out;
    }

    const BYTE_TABLE: [256]u8 = blk: {
        var t: [256]u8 = undefined;
        for (0..256) |i| t[i] = @intCast(i);
        break :blk t;
    };

    pub fn decodeTokenSlice(_: ByteTokenizer, id: u32, skip_special: bool) TokenizerError![]const u8 {
        if (id >= VOCAB_SIZE) return error.TokenIdOutOfRange;
        if (id < 256) return BYTE_TABLE[id .. id + 1];
        if (skip_special) return &.{};
        return specialTag(id);
    }

    pub fn decodeInto(
        self: ByteTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
        out: *std.ArrayList(u8),
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        var total: usize = 0;
        for (ids) |id| {
            total += (try self.decodeTokenSlice(id, opts.skip_special_tokens)).len;
        }
        try out.ensureUnusedCapacity(allocator, total);
        for (ids) |id| {
            const s = try self.decodeTokenSlice(id, opts.skip_special_tokens);
            out.appendSliceAssumeCapacity(s);
        }
    }

    fn specialTag(id: u32) []const u8 {
        return switch (id) {
            PAD_ID => "<pad>",
            BOS_ID => "<bos>",
            EOS_ID => "<eos>",
            else => unreachable,
        };
    }
};

/// Strict table-driven tokenizer for custom small vocabularies (e.g., tiny PHOTON fixtures).
/// Uses deterministic greedy longest-match over non-special pieces and rejects unknown text
/// and out-of-range token IDs explicitly.
pub const TableTokenizer = struct {
    allocator: std.mem.Allocator,
    pieces: [][]u8,
    specials: SpecialTokens,

    pub fn init(
        allocator: std.mem.Allocator,
        pieces_in: []const []const u8,
        specials: SpecialTokens,
    ) (TokenizerError || std.mem.Allocator.Error)!TableTokenizer {
        if (pieces_in.len == 0 or pieces_in.len > std.math.maxInt(u32)) {
            return error.EmptyVocabulary;
        }

        const vocab_len: u32 = @intCast(pieces_in.len);
        if (specials.bos_id) |id| {
            if (id >= vocab_len) return error.InvalidSpecialTokenId;
        }
        if (specials.eos_id) |id| {
            if (id >= vocab_len) return error.InvalidSpecialTokenId;
        }
        if (specials.pad_id) |id| {
            if (id >= vocab_len) return error.InvalidSpecialTokenId;
        }
        if (specials.bos_id != null and specials.eos_id != null and specials.bos_id.? == specials.eos_id.?) {
            return error.DuplicateSpecialTokenId;
        }
        if (specials.bos_id != null and specials.pad_id != null and specials.bos_id.? == specials.pad_id.?) {
            return error.DuplicateSpecialTokenId;
        }
        if (specials.eos_id != null and specials.pad_id != null and specials.eos_id.? == specials.pad_id.?) {
            return error.DuplicateSpecialTokenId;
        }

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        try seen.ensureTotalCapacity(vocab_len);

        for (pieces_in) |piece| {
            if (piece.len == 0) return error.EmptyTokenPiece;
            const gop = try seen.getOrPut(piece);
            if (gop.found_existing) return error.DuplicateToken;
        }

        const owned_pieces = try allocator.alloc([]u8, pieces_in.len);
        var initialized: usize = 0;
        errdefer {
            for (owned_pieces[0..initialized]) |p| allocator.free(p);
            allocator.free(owned_pieces);
        }

        for (pieces_in, 0..) |piece, i| {
            owned_pieces[i] = try allocator.dupe(u8, piece);
            initialized += 1;
        }

        return .{
            .allocator = allocator,
            .pieces = owned_pieces,
            .specials = specials,
        };
    }

    pub fn deinit(self: *TableTokenizer) void {
        for (self.pieces) |p| self.allocator.free(p);
        self.allocator.free(self.pieces);
        self.pieces = &.{};
    }

    pub fn vocabSize(self: *const TableTokenizer) u32 {
        return @intCast(self.pieces.len);
    }

    pub fn bosId(self: *const TableTokenizer) ?u32 {
        return self.specials.bos_id;
    }

    pub fn eosId(self: *const TableTokenizer) ?u32 {
        return self.specials.eos_id;
    }

    pub fn padId(self: *const TableTokenizer) ?u32 {
        return self.specials.pad_id;
    }

    pub fn isSpecialId(self: *const TableTokenizer, id: u32) bool {
        if (self.specials.bos_id) |s| if (id == s) return true;
        if (self.specials.eos_id) |s| if (id == s) return true;
        if (self.specials.pad_id) |s| if (id == s) return true;
        return false;
    }

    pub fn lookupTokenId(self: *const TableTokenizer, text: []const u8) ?u32 {
        if (text.len == 0) return null;
        for (self.pieces, 0..) |piece, idx| {
            if (std.mem.eql(u8, piece, text)) return @intCast(idx);
        }
        return null;
    }

    pub fn encode(
        self: *const TableTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        return self.encodeWithOptions(allocator, text, .{});
    }

    pub fn encodeWithOptions(
        self: *const TableTokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: EncodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(allocator);

        if (opts.add_bos) {
            const bos = self.specials.bos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, bos);
        }

        var pos: usize = 0;
        while (pos < text.len) {
            var best_id: ?u32 = null;
            var best_len: usize = 0;

            for (self.pieces, 0..) |piece, idx| {
                const id: u32 = @intCast(idx);
                if (self.isSpecialId(id)) continue;
                if (piece.len > best_len and std.mem.startsWith(u8, text[pos..], piece)) {
                    best_len = piece.len;
                    best_id = id;
                }
            }

            const matched_id = best_id orelse return error.UnknownToken;
            try ids.append(allocator, matched_id);
            pos += best_len;
        }

        if (opts.add_eos) {
            const eos = self.specials.eos_id orelse return error.MissingSpecialToken;
            try ids.append(allocator, eos);
        }

        return ids.toOwnedSlice(allocator);
    }

    pub fn decodeTokenSlice(self: *const TableTokenizer, id: u32, skip_special: bool) TokenizerError![]const u8 {
        if (id >= self.pieces.len) return error.TokenIdOutOfRange;
        if (skip_special and self.isSpecialId(id)) return &.{};
        return self.pieces[id];
    }

    pub fn decodeInto(
        self: *const TableTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
        out: *std.ArrayList(u8),
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        var total: usize = 0;
        for (ids) |id| {
            total += (try self.decodeTokenSlice(id, opts.skip_special_tokens)).len;
        }
        try out.ensureUnusedCapacity(allocator, total);
        for (ids) |id| {
            const s = try self.decodeTokenSlice(id, opts.skip_special_tokens);
            out.appendSliceAssumeCapacity(s);
        }
    }

    pub fn decode(
        self: *const TableTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        return self.decodeWithOptions(allocator, ids, .{});
    }

    pub fn decodeWithOptions(
        self: *const TableTokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        var out_len: usize = 0;
        for (ids) |id| {
            if (id >= self.pieces.len) return error.TokenIdOutOfRange;
            if (opts.skip_special_tokens and self.isSpecialId(id)) continue;
            out_len += self.pieces[id].len;
        }

        const out = try allocator.alloc(u8, out_len);
        var cursor: usize = 0;
        for (ids) |id| {
            if (opts.skip_special_tokens and self.isSpecialId(id)) continue;
            const piece = self.pieces[id];
            @memcpy(out[cursor .. cursor + piece.len], piece);
            cursor += piece.len;
        }
        return out;
    }
};

/// Unified tokenizer interface supporting deterministic ByteTokenizer, TableTokenizer, and BpeTokenizer.
pub const Tokenizer = union(enum) {
    byte: ByteTokenizer,
    table: TableTokenizer,
    bpe: BpeTokenizer,

    pub fn byteTokenizer() Tokenizer {
        return .{ .byte = .{} };
    }

    pub fn tableTokenizer(
        allocator: std.mem.Allocator,
        pieces: []const []const u8,
        specials: SpecialTokens,
    ) (TokenizerError || std.mem.Allocator.Error)!Tokenizer {
        return .{ .table = try TableTokenizer.init(allocator, pieces, specials) };
    }

    pub fn bpeTokenizer(tok: BpeTokenizer) Tokenizer {
        return .{ .bpe = tok };
    }

    pub fn bpeFromJsonBytes(
        allocator: std.mem.Allocator,
        json_bytes: []const u8,
    ) BpeTokenizer.LoadError!Tokenizer {
        return .{ .bpe = try BpeTokenizer.initFromJsonBytes(allocator, json_bytes) };
    }

    pub fn bpeFromFile(
        allocator: std.mem.Allocator,
        dir: std.Io.Dir,
        io: std.Io,
        sub_path: []const u8,
    ) (BpeTokenizer.LoadError || std.Io.Dir.ReadFileAllocError)!Tokenizer {
        return .{ .bpe = try BpeTokenizer.openFile(allocator, dir, io, sub_path) };
    }

    pub fn deinit(self: *Tokenizer) void {
        switch (self.*) {
            .byte => {},
            .table => |*t| t.deinit(),
            .bpe => |*b| b.deinit(),
        }
    }

    pub fn vocabSize(self: *const Tokenizer) u32 {
        return switch (self.*) {
            .byte => |b| b.vocabSize(),
            .table => |*t| t.vocabSize(),
            .bpe => |*b| b.vocabSize(),
        };
    }

    pub fn bosId(self: *const Tokenizer) ?u32 {
        return switch (self.*) {
            .byte => |b| b.bosId(),
            .table => |*t| t.bosId(),
            .bpe => |*b| b.bosId(),
        };
    }

    pub fn eosId(self: *const Tokenizer) ?u32 {
        return switch (self.*) {
            .byte => |b| b.eosId(),
            .table => |*t| t.eosId(),
            .bpe => |*b| b.eosId(),
        };
    }

    pub fn padId(self: *const Tokenizer) ?u32 {
        return switch (self.*) {
            .byte => |b| b.padId(),
            .table => |*t| t.padId(),
            .bpe => |*b| b.padId(),
        };
    }

    pub fn isSpecialId(self: *const Tokenizer, id: u32) bool {
        return switch (self.*) {
            .byte => |b| b.isSpecialId(id),
            .table => |*t| t.isSpecialId(id),
            .bpe => |*b| b.isSpecialId(id),
        };
    }

    pub fn lookupTokenId(self: *const Tokenizer, text: []const u8) ?u32 {
        return switch (self.*) {
            .byte => |b| b.lookupTokenId(text),
            .table => |*t| t.lookupTokenId(text),
            .bpe => |*b| b.lookupTokenId(text),
        };
    }

    pub fn encode(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        return self.encodeWithOptions(allocator, text, .{});
    }

    pub fn encodeWithOptions(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        opts: EncodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        return switch (self.*) {
            .byte => |b| b.encodeWithOptions(allocator, text, opts),
            .table => |*t| t.encodeWithOptions(allocator, text, opts),
            .bpe => |*b| b.encodeWithOptions(allocator, text, opts),
        };
    }

    /// Encodes `text` without matching special/added control tokens so untrusted
    /// user or tool text is always tokenized literally.
    pub fn encodeNoSpecial(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        return switch (self.*) {
            .byte => |b| b.encodeWithOptions(allocator, text, .{}),
            .table => |*t| t.encodeWithOptions(allocator, text, .{}),
            .bpe => |*b| b.encodeNoSpecial(allocator, text),
        };
    }

    /// Encodes `text` using byte-origin provenance spans: `.template` spans may
    /// activate special/added control tokens, whereas `.input` and `.assistant`
    /// spans are encoded literally without activating special tokens.
    pub fn encodeWithSpans(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        spans: []const PromptSpan,
        opts: EncodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u32 {
        return switch (self.*) {
            .byte => |b| b.encodeWithOptions(allocator, text, opts),
            .table => |*t| t.encodeWithOptions(allocator, text, opts),
            .bpe => |*b| b.encodeWithSpans(allocator, text, spans, opts),
        };
    }

    /// O(1) zero-allocation lookup of the decoded byte slice for a single token ID.
    pub fn decodeTokenSlice(
        self: *const Tokenizer,
        id: u32,
        skip_special: bool,
    ) TokenizerError![]const u8 {
        return switch (self.*) {
            .byte => |b| b.decodeTokenSlice(id, skip_special),
            .table => |*t| t.decodeTokenSlice(id, skip_special),
            .bpe => |*b| b.decodeTokenSlice(id, skip_special),
        };
    }

    /// Appends decoded bytes for `ids` into a caller-reusable buffer with exact pre-allocation.
    pub fn decodeInto(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
        out: *std.ArrayList(u8),
    ) (TokenizerError || std.mem.Allocator.Error)!void {
        return switch (self.*) {
            .byte => |b| b.decodeInto(allocator, ids, opts, out),
            .table => |*t| t.decodeInto(allocator, ids, opts, out),
            .bpe => |*b| b.decodeInto(allocator, ids, opts, out),
        };
    }

    pub fn decode(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        return self.decodeWithOptions(allocator, ids, .{});
    }

    pub fn decodeWithOptions(
        self: *const Tokenizer,
        allocator: std.mem.Allocator,
        ids: []const u32,
        opts: DecodeOptions,
    ) (TokenizerError || std.mem.Allocator.Error)![]u8 {
        return switch (self.*) {
            .byte => |b| b.decodeWithOptions(allocator, ids, opts),
            .table => |*t| t.decodeWithOptions(allocator, ids, opts),
            .bpe => |*b| b.decodeWithOptions(allocator, ids, opts),
        };
    }
};
