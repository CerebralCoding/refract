const std = @import("std");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const template = @import("template.zig");

pub const MAX_JSON_DEPTH: usize = 16;
pub const MAX_STRING_BYTES: usize = 256;
pub const MAX_KEY_BYTES: usize = 96;
pub const MAX_ENUM_BYTES: usize = 128;
pub const MAX_NUM_DIGITS: u8 = 15;
pub const MAX_WS_RUN: u8 = 2;
pub const MAX_DECLARED_TOOLS: usize = 32;
pub const MAX_SCHEMA_PROPS: usize = 64;
pub const MAX_SCHEMA_NODES: usize = 512;

pub const SCHEMA_ANY_ID: u16 = 0;
pub const SCHEMA_ANY_OBJ_ID: u16 = 1;

pub const TokenFlags = packed struct(u8) {
    is_special: bool = false,
    is_empty: bool = false,
    is_whitespace: bool = false,
    is_plain_str_body: bool = false,
    is_digits_only: bool = false,
    is_valid_utf8: bool = false,
    _pad: u2 = 0,
};

/// Precomputed per-vocabulary byte table & first-byte inverted index built ONCE at
/// startup so per-step constrained JSON/Schema/tool-call logit masking runs in
/// sub-millisecond time across 128K–152K vocabularies with zero per-step heap allocations.
/// Platform-independent (zero Metal/GPU imports).
pub const VocabByteTable = struct {
    allocator: std.mem.Allocator,
    vocab_size: usize,
    raw_bytes: []u8,
    offsets: []u32,
    lengths: []u16,
    second_bytes: []u8,
    flags: []TokenFlags,
    bucket_offsets: [257]u32,
    bucket_ids: []u32,
    /// Non-stop special tokens whose decoded text matches a think/tool tag
    /// (e.g. `<think>`, `</think>`, `<|channel>thought`, `<channel|>`, `<tool_call>`, `</tool_call>`).
    special_tag_ids: []u32,
    specials: template.SpecialTokenIds,

    pub fn init(allocator: std.mem.Allocator, tok: *const model.Tokenizer) !VocabByteTable {
        const vocab_size: usize = tok.vocabSize();
        const specials = template.SpecialTokenIds.detect(tok);

        const offsets = try allocator.alloc(u32, vocab_size);
        errdefer allocator.free(offsets);
        const lengths = try allocator.alloc(u16, vocab_size);
        errdefer allocator.free(lengths);
        const second_bytes = try allocator.alloc(u8, vocab_size);
        errdefer allocator.free(second_bytes);
        const flags = try allocator.alloc(TokenFlags, vocab_size);
        errdefer allocator.free(flags);

        var raw: std.ArrayList(u8) = .empty;
        errdefer raw.deinit(allocator);
        try raw.ensureTotalCapacity(allocator, vocab_size * 6);

        var bucket_counts: [256]u32 = @splat(0);
        var special_tags: std.ArrayList(u32) = .empty;
        errdefer special_tags.deinit(allocator);

        var tok_scratch: std.ArrayList(u8) = .empty;
        defer tok_scratch.deinit(allocator);

        for (0..vocab_size) |i| {
            const id: u32 = @intCast(i);
            const is_spec = tok.isSpecialId(id);
            var single_byte_buf: [1]u8 = undefined;
            const bytes: []const u8 = switch (tok.*) {
                .bpe => |*bpe| try bpe.decodeSingleTokenInto(id, allocator, &tok_scratch),
                .table => |*tbl| tbl.pieces[i],
                .byte => blk: {
                    if (id < 256) {
                        single_byte_buf[0] = @intCast(id);
                        break :blk &single_byte_buf;
                    }
                    break :blk switch (id) {
                        model.ByteTokenizer.PAD_ID => "<pad>",
                        model.ByteTokenizer.BOS_ID => "<bos>",
                        model.ByteTokenizer.EOS_ID => "<eos>",
                        else => &.{},
                    };
                },
            };

            const capped_len: usize = @min(bytes.len, std.math.maxInt(u16));
            const off: u32 = @intCast(raw.items.len);
            try raw.appendSlice(allocator, bytes[0..capped_len]);

            offsets[i] = off;
            lengths[i] = @intCast(capped_len);
            second_bytes[i] = if (capped_len >= 2) bytes[1] else 0;

            var f = TokenFlags{
                .is_special = is_spec,
                .is_empty = capped_len == 0,
            };
            if (!is_spec and capped_len > 0) {
                const slice = bytes[0..capped_len];
                var all_ws = true;
                var all_digits = true;
                var plain_str = true;
                for (slice) |b| {
                    if (b != ' ' and b != '\t' and b != '\n' and b != '\r') all_ws = false;
                    if (b < '0' or b > '9') all_digits = false;
                    if (b < 0x20 or b == '"' or b == '\\') plain_str = false;
                }
                const utf8_ok = std.unicode.utf8ValidateSlice(slice);
                f.is_whitespace = all_ws;
                f.is_digits_only = all_digits;
                f.is_valid_utf8 = utf8_ok;
                f.is_plain_str_body = plain_str and utf8_ok;
                bucket_counts[slice[0]] += 1;
            } else if (is_spec and capped_len > 0 and !specials.isStopTokenId(id)) {
                const slice = bytes[0..capped_len];
                if (std.unicode.utf8ValidateSlice(slice)) {
                    f.is_valid_utf8 = true;
                    if (isSpecialControlTagBytes(slice)) {
                        try special_tags.append(allocator, id);
                    }
                }
            }
            flags[i] = f;
        }

        var bucket_offsets: [257]u32 = undefined;
        var running: u32 = 0;
        for (0..256) |b| {
            bucket_offsets[b] = running;
            running += bucket_counts[b];
        }
        bucket_offsets[256] = running;

        const bucket_ids = try allocator.alloc(u32, running);
        errdefer allocator.free(bucket_ids);

        var cursors: [256]u32 = undefined;
        @memcpy(&cursors, bucket_offsets[0..256]);
        for (0..vocab_size) |i| {
            const f = flags[i];
            if (f.is_special or f.is_empty) continue;
            const first_b = raw.items[offsets[i]];
            bucket_ids[cursors[first_b]] = @intCast(i);
            cursors[first_b] += 1;
        }

        // Sort each first-byte bucket lexicographically by token bytes so `applyMask` can
        // share incremental DFA prefix states and prune entire invalid subtrees in O(1).
        const BucketSortCtx = struct {
            raw_bytes: []const u8,
            offs: []const u32,
            lens: []const u16,

            fn lessThan(ctx: @This(), a: u32, b: u32) bool {
                const sa = ctx.raw_bytes[ctx.offs[a] .. ctx.offs[a] + ctx.lens[a]];
                const sb = ctx.raw_bytes[ctx.offs[b] .. ctx.offs[b] + ctx.lens[b]];
                const ord = std.mem.order(u8, sa, sb);
                if (ord != .eq) return ord == .lt;
                return a < b;
            }
        };
        const sort_ctx = BucketSortCtx{
            .raw_bytes = raw.items,
            .offs = offsets,
            .lens = lengths,
        };
        for (0..256) |b| {
            const b_start = bucket_offsets[b];
            const b_end = bucket_offsets[b + 1];
            if (b_end - b_start > 1) {
                std.mem.sort(u32, bucket_ids[b_start..b_end], sort_ctx, BucketSortCtx.lessThan);
            }
        }

        return .{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .raw_bytes = try raw.toOwnedSlice(allocator),
            .offsets = offsets,
            .lengths = lengths,
            .second_bytes = second_bytes,
            .flags = flags,
            .bucket_offsets = bucket_offsets,
            .bucket_ids = bucket_ids,
            .special_tag_ids = try special_tags.toOwnedSlice(allocator),
            .specials = specials,
        };
    }

    pub fn deinit(self: *VocabByteTable) void {
        self.allocator.free(self.raw_bytes);
        self.allocator.free(self.offsets);
        self.allocator.free(self.lengths);
        self.allocator.free(self.second_bytes);
        self.allocator.free(self.flags);
        self.allocator.free(self.bucket_ids);
        self.allocator.free(self.special_tag_ids);
        self.raw_bytes = &.{};
        self.offsets = &.{};
        self.lengths = &.{};
        self.second_bytes = &.{};
        self.flags = &.{};
        self.bucket_ids = &.{};
        self.special_tag_ids = &.{};
    }

    pub inline fn tokenBytes(self: *const VocabByteTable, id: u32) []const u8 {
        const idx: usize = id;
        const off: usize = self.offsets[idx];
        const len: usize = self.lengths[idx];
        return self.raw_bytes[off .. off + len];
    }

    pub inline fn bucket(self: *const VocabByteTable, first_byte: u8) []const u32 {
        const start = self.bucket_offsets[first_byte];
        const end = self.bucket_offsets[@as(usize, first_byte) + 1];
        return self.bucket_ids[start..end];
    }
};

pub const SchemaTypeMask = packed struct(u8) {
    object: bool = true,
    array: bool = true,
    string: bool = true,
    integer: bool = true,
    number: bool = true,
    boolean: bool = true,
    null_type: bool = true,
    _pad: u1 = 0,

    pub const ANY: SchemaTypeMask = .{};
    pub const NONE: SchemaTypeMask = .{
        .object = false,
        .array = false,
        .string = false,
        .integer = false,
        .number = false,
        .boolean = false,
        .null_type = false,
    };
    pub const OBJECT_ONLY: SchemaTypeMask = .{
        .object = true,
        .array = false,
        .string = false,
        .integer = false,
        .number = false,
        .boolean = false,
        .null_type = false,
    };

    pub fn isEmpty(self: SchemaTypeMask) bool {
        return !self.object and !self.array and !self.string and !self.integer and !self.number and !self.boolean and !self.null_type;
    }

    pub fn allowsNumber(self: SchemaTypeMask) bool {
        return self.integer or self.number;
    }
};

pub const SchemaProp = struct {
    name: []const u8,
    schema_id: u16,
};

pub const SchemaNode = struct {
    types: SchemaTypeMask = SchemaTypeMask.ANY,
    props: []const SchemaProp = &.{},
    required_mask: u64 = 0,
    additional_props_allowed: bool = true,
    additional_props_schema: u16 = SCHEMA_ANY_ID,
    items_schema: u16 = SCHEMA_ANY_ID,
    min_items: u16 = 0,
    max_items: u16 = 65535,
    min_length: u16 = 0,
    max_length: u16 = MAX_STRING_BYTES,
    /// Canonical JSON-encoded literals for `enum` / `const` (e.g. `"\"ok\""`, `"42"`, `"true"`).
    enum_literals: []const []const u8 = &.{},

    pub fn allPropsMask(self: *const SchemaNode) u64 {
        if (self.props.len == 0) return 0;
        if (self.props.len >= 64) return std.math.maxInt(u64);
        return (@as(u64, 1) << @intCast(self.props.len)) - 1;
    }

    pub fn hasUnseenAllowedKey(self: *const SchemaNode, seen_mask: u64) bool {
        if (self.additional_props_allowed) return true;
        return (self.allPropsMask() & ~seen_mask) != 0;
    }

    pub fn findPropIndex(self: *const SchemaNode, key: []const u8) ?usize {
        for (self.props, 0..) |p, idx| {
            if (std.mem.eql(u8, p.name, key)) return idx;
        }
        return null;
    }
};

pub const SchemaCompileError = error{
    InvalidSchemaJson,
    SchemaTooComplex,
} || std.mem.Allocator.Error;

/// Arena-owned compiled JSON Schema node graph referenced by `u16` node IDs.
pub const CompiledSchema = struct {
    arena: std.heap.ArenaAllocator,
    nodes: []SchemaNode,
    root_id: u16,

    pub fn initAnyObject(allocator: std.mem.Allocator) std.mem.Allocator.Error!CompiledSchema {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();
        const nodes = try aa.alloc(SchemaNode, 2);
        nodes[SCHEMA_ANY_ID] = .{ .types = SchemaTypeMask.ANY };
        nodes[SCHEMA_ANY_OBJ_ID] = .{ .types = SchemaTypeMask.OBJECT_ONLY };
        return .{
            .arena = arena,
            .nodes = nodes,
            .root_id = SCHEMA_ANY_OBJ_ID,
        };
    }

    pub fn compileJson(allocator: std.mem.Allocator, schema_json: []const u8) SchemaCompileError!CompiledSchema {
        const trimmed = std.mem.trim(u8, schema_json, " \t\r\n");
        if (trimmed.len == 0) return initAnyObject(allocator);

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidSchemaJson,
        };
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidSchemaJson;

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        var nodes: std.ArrayList(SchemaNode) = .empty;
        try nodes.append(aa, .{ .types = SchemaTypeMask.ANY });
        try nodes.append(aa, .{ .types = SchemaTypeMask.OBJECT_ONLY });

        const root_id = try compileValue(aa, &nodes, parsed.value.object, parsed.value.object, 0);
        return .{
            .arena = arena,
            .nodes = try nodes.toOwnedSlice(aa),
            .root_id = root_id,
        };
    }

    pub fn deinit(self: *CompiledSchema) void {
        self.arena.deinit();
        self.nodes = &.{};
    }

    pub inline fn node(self: *const CompiledSchema, id: u16) *const SchemaNode {
        if (id < self.nodes.len) return &self.nodes[id];
        return &self.nodes[SCHEMA_ANY_ID];
    }
};

fn resolveLocalRef(root: std.json.ObjectMap, ref_str: []const u8) ?std.json.ObjectMap {
    if (!std.mem.startsWith(u8, ref_str, "#/")) return null;
    var cur: std.json.Value = .{ .object = root };
    var it = std.mem.splitScalar(u8, ref_str[2..], '/');
    while (it.next()) |seg| {
        if (cur != .object) return null;
        cur = cur.object.get(seg) orelse return null;
    }
    return if (cur == .object) cur.object else null;
}

fn parseTypeName(mask: *SchemaTypeMask, name: []const u8) void {
    if (std.mem.eql(u8, name, "object")) mask.object = true else if (std.mem.eql(u8, name, "array")) mask.array = true else if (std.mem.eql(u8, name, "string")) mask.string = true else if (std.mem.eql(u8, name, "integer")) mask.integer = true else if (std.mem.eql(u8, name, "number")) mask.number = true else if (std.mem.eql(u8, name, "boolean")) mask.boolean = true else if (std.mem.eql(u8, name, "null")) mask.null_type = true;
}

fn serializeCanonicalLiteral(aa: std.mem.Allocator, val: std.json.Value) std.mem.Allocator.Error!?[]u8 {
    var buf: std.ArrayList(u8) = .empty;
    switch (val) {
        .null => try buf.appendSlice(aa, "null"),
        .bool => |b| try buf.appendSlice(aa, if (b) "true" else "false"),
        .integer => |n| {
            var nb: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&nb, "{d}", .{n}) catch unreachable;
            try buf.appendSlice(aa, s);
        },
        .float => |f| {
            if (!std.math.isFinite(f)) return null;
            var nb: [64]u8 = undefined;
            const s = std.fmt.bufPrint(&nb, "{d}", .{f}) catch unreachable;
            try buf.appendSlice(aa, s);
        },
        .number_string => |s| try buf.appendSlice(aa, s),
        .string => |s| try template.appendJsonQuotedString(&buf, aa, s),
        else => return null,
    }
    if (buf.items.len == 0 or buf.items.len > MAX_ENUM_BYTES) return null;
    return try buf.toOwnedSlice(aa);
}

fn compileValue(
    aa: std.mem.Allocator,
    nodes: *std.ArrayList(SchemaNode),
    root: std.json.ObjectMap,
    obj: std.json.ObjectMap,
    depth: usize,
) SchemaCompileError!u16 {
    if (depth >= MAX_JSON_DEPTH or nodes.items.len >= MAX_SCHEMA_NODES) {
        return SCHEMA_ANY_ID;
    }

    if (obj.get("$ref")) |rv| {
        if (rv == .string) {
            if (resolveLocalRef(root, rv.string)) |target| {
                return compileValue(aa, nodes, root, target, depth + 1);
            }
        }
    }

    // Reserve slot before recursing into children so indices stay stable.
    const my_id: u16 = @intCast(nodes.items.len);
    try nodes.append(aa, .{});

    var result = SchemaNode{};

    // 1. `type` (string or array of strings; infer object/array if properties/items present without type).
    if (obj.get("type")) |tv| {
        var mask = SchemaTypeMask.NONE;
        switch (tv) {
            .string => |s| parseTypeName(&mask, s),
            .array => |arr| {
                for (arr.items) |it| {
                    if (it == .string) parseTypeName(&mask, it.string);
                }
            },
            else => {},
        }
        result.types = if (mask.isEmpty()) SchemaTypeMask.ANY else mask;
    } else if (obj.get("properties") != null or obj.get("required") != null or obj.get("additionalProperties") != null) {
        result.types = SchemaTypeMask.OBJECT_ONLY;
    } else if (obj.get("items") != null) {
        result.types = .{
            .object = false,
            .array = true,
            .string = false,
            .integer = false,
            .number = false,
            .boolean = false,
            .null_type = false,
        };
    }

    // 2. `enum` / `const`
    if (obj.get("const")) |cv| {
        if (try serializeCanonicalLiteral(aa, cv)) |lit| {
            const list = try aa.alloc([]const u8, 1);
            list[0] = lit;
            result.enum_literals = list;
        }
    } else if (obj.get("enum")) |ev| {
        if (ev == .array) {
            var lits: std.ArrayList([]const u8) = .empty;
            for (ev.array.items) |item| {
                if (try serializeCanonicalLiteral(aa, item)) |lit| {
                    try lits.append(aa, lit);
                }
            }
            if (lits.items.len > 0) {
                result.enum_literals = try lits.toOwnedSlice(aa);
            }
        }
    }

    // 3. String length constraints
    if (obj.get("minLength")) |v| {
        if (v == .integer and v.integer >= 0) {
            const clamped: usize = @min(@as(usize, @intCast(v.integer)), MAX_STRING_BYTES);
            result.min_length = @intCast(clamped);
        }
    }
    if (obj.get("maxLength")) |v| {
        if (v == .integer and v.integer >= 0) {
            const clamped: usize = @min(@as(usize, @intCast(v.integer)), MAX_STRING_BYTES);
            result.max_length = @intCast(clamped);
        }
    }
    if (result.min_length > result.max_length) {
        result.min_length = result.max_length;
    }

    // 4. Array constraints
    if (obj.get("minItems")) |v| {
        if (v == .integer and v.integer >= 0) {
            const clamped: usize = @min(@as(usize, @intCast(v.integer)), 1024);
            result.min_items = @intCast(clamped);
        }
    }
    if (obj.get("maxItems")) |v| {
        if (v == .integer and v.integer >= 0) {
            const clamped: usize = @min(@as(usize, @intCast(v.integer)), 65535);
            result.max_items = @intCast(clamped);
        }
    }
    if (result.min_items > result.max_items) {
        result.min_items = result.max_items;
    }
    if (obj.get("items")) |iv| {
        if (iv == .object) {
            result.items_schema = try compileValue(aa, nodes, root, iv.object, depth + 1);
        }
    }

    // 5. Object `properties`, `required`, `additionalProperties`
    var props_list: std.ArrayList(SchemaProp) = .empty;
    if (obj.get("properties")) |pv| {
        if (pv == .object) {
            var it = pv.object.iterator();
            while (it.next()) |kv| {
                if (props_list.items.len >= MAX_SCHEMA_PROPS) break;
                const k = kv.key_ptr.*;
                if (!isSafeSchemaKey(k)) continue;
                const child_id: u16 = if (kv.value_ptr.* == .object)
                    try compileValue(aa, nodes, root, kv.value_ptr.object, depth + 1)
                else
                    SCHEMA_ANY_ID;
                try props_list.append(aa, .{
                    .name = try aa.dupe(u8, k),
                    .schema_id = child_id,
                });
            }
        }
    }

    var req_mask: u64 = 0;
    if (obj.get("required")) |rv| {
        if (rv == .array) {
            for (rv.array.items) |item| {
                if (item != .string) continue;
                const rk = item.string;
                if (!isSafeSchemaKey(rk)) continue;
                var found_idx: ?usize = null;
                for (props_list.items, 0..) |p, idx| {
                    if (std.mem.eql(u8, p.name, rk)) {
                        found_idx = idx;
                        break;
                    }
                }
                if (found_idx) |idx| {
                    req_mask |= (@as(u64, 1) << @intCast(idx));
                } else if (props_list.items.len < MAX_SCHEMA_PROPS) {
                    const idx = props_list.items.len;
                    try props_list.append(aa, .{
                        .name = try aa.dupe(u8, rk),
                        .schema_id = SCHEMA_ANY_ID,
                    });
                    req_mask |= (@as(u64, 1) << @intCast(idx));
                }
            }
        }
    }
    result.props = try props_list.toOwnedSlice(aa);
    result.required_mask = req_mask;

    if (obj.get("additionalProperties")) |ap| {
        switch (ap) {
            .bool => |b| result.additional_props_allowed = b,
            .object => |sub| {
                result.additional_props_allowed = true;
                result.additional_props_schema = try compileValue(aa, nodes, root, sub, depth + 1);
            },
            else => {},
        }
    }

    nodes.items[my_id] = result;
    return my_id;
}

const Container = enum(u8) {
    object,
    array,
};

const ContainerFrame = struct {
    kind: Container = .object,
    schema_id: u16 = SCHEMA_ANY_ID,
    seen_props_mask: u64 = 0,
    elem_count: u16 = 0,
};

const LitKind = enum(u8) {
    lit_true,
    lit_false,
    lit_null,

    fn text(self: LitKind) []const u8 {
        return switch (self) {
            .lit_true => "true",
            .lit_false => "false",
            .lit_null => "null",
        };
    }
};

const JsonKind = enum(u8) {
    expect_root_val,
    expect_val,
    expect_key_or_obj_close,
    expect_key,
    expect_colon,
    expect_arr_val_or_close,
    in_string,
    in_escape,
    in_unicode,
    in_num_sign,
    in_num_zero,
    in_num_int,
    in_num_dot,
    in_num_frac,
    in_num_exp,
    in_num_exp_sign,
    in_num_exp_digits,
    in_lit,
    in_enum,
    after_val,
    done,
};

const DEFAULT_ANY_NODES = [_]SchemaNode{
    .{ .types = SchemaTypeMask.ANY },
    .{ .types = SchemaTypeMask.OBJECT_ONLY },
};

fn nodeFromOptionalSchema(schema: ?*const CompiledSchema, id: u16) *const SchemaNode {
    if (schema) |s| return s.node(id);
    if (id < DEFAULT_ANY_NODES.len) return &DEFAULT_ANY_NODES[id];
    return &DEFAULT_ANY_NODES[SCHEMA_ANY_ID];
}

/// Stack-allocated, copyable RFC 8259 + JSON Schema incremental byte state machine.
pub const JsonState = struct {
    kind: JsonKind = .expect_root_val,
    stack: [MAX_JSON_DEPTH]ContainerFrame = @splat(.{}),
    depth: u8 = 0,
    cur_schema_id: u16 = SCHEMA_ANY_OBJ_ID,
    is_key_string: bool = false,
    is_integer_only: bool = false,
    str_len: u16 = 0,
    num_digits: u8 = 0,
    ws_run: u8 = 0,
    unicode_rem: u8 = 0,
    unicode_first_is_d: bool = false,
    lit_kind: LitKind = .lit_true,
    lit_pos: u8 = 0,
    key_len: u8 = 0,
    key_buf: [MAX_KEY_BYTES]u8 = @splat(0),
    enum_len: u8 = 0,
    enum_buf: [MAX_ENUM_BYTES]u8 = @splat(0),

    pub fn initObject() JsonState {
        return .{
            .kind = .expect_root_val,
            .cur_schema_id = SCHEMA_ANY_OBJ_ID,
        };
    }

    pub fn initWithSchema(root_schema_id: u16) JsonState {
        return .{
            .kind = .expect_root_val,
            .cur_schema_id = root_schema_id,
        };
    }

    fn isWs(b: u8) bool {
        return b == ' ' or b == '\t' or b == '\n' or b == '\r';
    }

    fn allowWs(self: *JsonState, b: u8, force_close: bool) bool {
        if (!isWs(b)) return false;
        if (force_close or self.ws_run >= MAX_WS_RUN) return false;
        self.ws_run += 1;
        return true;
    }

    fn isHex(b: u8) bool {
        return (b >= '0' and b <= '9') or (b >= 'a' and b <= 'f') or (b >= 'A' and b <= 'F');
    }

    fn finishValue(self: *JsonState) void {
        self.ws_run = 0;
        self.is_integer_only = false;
        if (self.depth == 0) {
            self.kind = .done;
        } else {
            if (self.stack[self.depth - 1].kind == .array) {
                self.stack[self.depth - 1].elem_count +|= 1;
            }
            self.kind = .after_val;
        }
    }

    fn canCloseContainer(self: *const JsonState, schema: ?*const CompiledSchema) bool {
        if (self.depth == 0) return false;
        const frame = &self.stack[self.depth - 1];
        const node = nodeFromOptionalSchema(schema, frame.schema_id);
        return switch (frame.kind) {
            .object => (node.required_mask & ~frame.seen_props_mask) == 0,
            .array => frame.elem_count >= node.min_items,
        };
    }

    fn canContinueContainer(self: *const JsonState, schema: ?*const CompiledSchema, force_close: bool) bool {
        if (self.depth == 0) return false;
        const frame = &self.stack[self.depth - 1];
        const node = nodeFromOptionalSchema(schema, frame.schema_id);
        return switch (frame.kind) {
            .object => blk: {
                const missing_req = (node.required_mask & ~frame.seen_props_mask) != 0;
                if (force_close) break :blk missing_req;
                break :blk node.hasUnseenAllowedKey(frame.seen_props_mask);
            },
            .array => blk: {
                if (frame.elem_count >= node.max_items) break :blk false;
                if (force_close) break :blk frame.elem_count < node.min_items;
                break :blk true;
            },
        };
    }

    fn stepDelimiterAfterValue(
        self: *JsonState,
        b: u8,
        schema: ?*const CompiledSchema,
        force_close: bool,
    ) bool {
        if (self.depth == 0) return false;
        if (self.allowWs(b, force_close)) {
            self.kind = .after_val;
            return true;
        }
        const frame = &self.stack[self.depth - 1];
        if (b == ',' and self.canContinueContainer(schema, force_close)) {
            self.ws_run = 0;
            if (frame.kind == .object) {
                self.kind = .expect_key;
            } else {
                const arr_node = nodeFromOptionalSchema(schema, frame.schema_id);
                self.cur_schema_id = arr_node.items_schema;
                self.kind = .expect_val;
            }
            return true;
        }
        if (((frame.kind == .object and b == '}') or (frame.kind == .array and b == ']')) and
            self.canCloseContainer(schema))
        {
            self.depth -= 1;
            self.finishValue();
            return true;
        }
        return false;
    }

    pub fn isRootEnumComplete(self: *const JsonState, schema: ?*const CompiledSchema) bool {
        if (self.kind != .in_enum or self.depth != 0) return false;
        const node = nodeFromOptionalSchema(schema, self.cur_schema_id);
        const cur = self.enum_buf[0..self.enum_len];
        for (node.enum_literals) |lit| {
            if (std.mem.eql(u8, lit, cur)) return true;
        }
        return false;
    }

    pub fn isRootNumberComplete(self: *const JsonState) bool {
        if (self.depth != 0) return false;
        return switch (self.kind) {
            .in_num_zero, .in_num_int, .in_num_frac, .in_num_exp_digits => true,
            else => false,
        };
    }

    pub fn stepByte(self: *JsonState, b: u8, force_close: bool) bool {
        return self.stepByteWithSchema(b, null, force_close);
    }

    pub fn stepByteWithSchema(
        self: *JsonState,
        b: u8,
        schema: ?*const CompiledSchema,
        force_close: bool,
    ) bool {
        switch (self.kind) {
            .done => return false,
            .expect_root_val => {
                if (self.allowWs(b, force_close)) return true;
                return self.startValue(b, schema, force_close);
            },
            .expect_key_or_obj_close => {
                if (self.allowWs(b, force_close)) return true;
                if (b == '}') {
                    if (self.depth == 0 or self.stack[self.depth - 1].kind != .object) return false;
                    if (!self.canCloseContainer(schema)) return false;
                    self.depth -= 1;
                    self.finishValue();
                    return true;
                }
                if (b == '"' and self.canContinueContainer(schema, force_close)) {
                    self.ws_run = 0;
                    self.is_key_string = true;
                    self.str_len = 0;
                    self.key_len = 0;
                    self.kind = .in_string;
                    return true;
                }
                return false;
            },
            .expect_key => {
                if (self.allowWs(b, force_close)) return true;
                if (b == '"') {
                    self.ws_run = 0;
                    self.is_key_string = true;
                    self.str_len = 0;
                    self.key_len = 0;
                    self.kind = .in_string;
                    return true;
                }
                return false;
            },
            .expect_colon => {
                if (self.allowWs(b, force_close)) return true;
                if (b == ':') {
                    self.ws_run = 0;
                    self.kind = .expect_val;
                    return true;
                }
                return false;
            },
            .expect_arr_val_or_close => {
                if (self.allowWs(b, force_close)) return true;
                if (b == ']') {
                    if (self.depth == 0 or self.stack[self.depth - 1].kind != .array) return false;
                    if (!self.canCloseContainer(schema)) return false;
                    self.depth -= 1;
                    self.finishValue();
                    return true;
                }
                if (!self.canContinueContainer(schema, force_close)) return false;
                const frame = &self.stack[self.depth - 1];
                const arr_node = nodeFromOptionalSchema(schema, frame.schema_id);
                self.cur_schema_id = arr_node.items_schema;
                return self.startValue(b, schema, force_close);
            },
            .expect_val => {
                if (self.allowWs(b, force_close)) return true;
                return self.startValue(b, schema, force_close);
            },
            .in_string => {
                if (self.is_key_string) {
                    return self.stepKeyByte(b, schema, force_close);
                }
                const node = nodeFromOptionalSchema(schema, self.cur_schema_id);
                if (b == '"') {
                    if (self.str_len < node.min_length and !force_close) return false;
                    self.ws_run = 0;
                    self.finishValue();
                    return true;
                }
                const effective_max: usize = @min(node.max_length, MAX_STRING_BYTES);
                if (self.str_len >= effective_max) return false;
                if (force_close and self.str_len >= node.min_length) return false;
                if (b < 0x20) return false;
                if (b == '\\') {
                    if (force_close) return false;
                    self.str_len += 1;
                    self.kind = .in_escape;
                    return true;
                }
                self.str_len += 1;
                return true;
            },
            .in_escape => {
                switch (b) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                        self.kind = .in_string;
                        return true;
                    },
                    'u' => {
                        self.unicode_rem = 4;
                        self.unicode_first_is_d = false;
                        self.kind = .in_unicode;
                        return true;
                    },
                    else => return false,
                }
            },
            .in_unicode => {
                if (!isHex(b)) return false;
                if (self.unicode_rem == 4) {
                    self.unicode_first_is_d = (b == 'd' or b == 'D');
                } else if (self.unicode_rem == 3 and self.unicode_first_is_d) {
                    // Reject UTF-16 surrogate codepoints (`\uD800`..`\uDFFF`) so JSON is strictly RFC 8259 valid UTF-8.
                    if (b < '0' or b > '7') return false;
                }
                self.unicode_rem -= 1;
                if (self.unicode_rem == 0) {
                    self.kind = .in_string;
                }
                return true;
            },
            .in_num_sign => {
                if (b == '0' and !self.is_integer_only) {
                    self.num_digits = 1;
                    self.kind = .in_num_zero;
                    return true;
                }
                if (b >= '1' and b <= '9') {
                    self.num_digits = 1;
                    self.kind = .in_num_int;
                    return true;
                }
                return false;
            },
            .in_num_zero => {
                if (!force_close and !self.is_integer_only and b == '.') {
                    self.num_digits = 0;
                    self.kind = .in_num_dot;
                    return true;
                }
                if (!force_close and !self.is_integer_only and (b == 'e' or b == 'E')) {
                    self.num_digits = 0;
                    self.kind = .in_num_exp;
                    return true;
                }
                if (self.depth == 0) return false;
                self.finishValue();
                return self.stepDelimiterAfterValue(b, schema, force_close);
            },
            .in_num_int => {
                if (!force_close and self.num_digits < MAX_NUM_DIGITS and b >= '0' and b <= '9') {
                    self.num_digits += 1;
                    return true;
                }
                if (!force_close and !self.is_integer_only and b == '.') {
                    self.num_digits = 0;
                    self.kind = .in_num_dot;
                    return true;
                }
                if (!force_close and !self.is_integer_only and (b == 'e' or b == 'E')) {
                    self.num_digits = 0;
                    self.kind = .in_num_exp;
                    return true;
                }
                if (self.depth == 0) return false;
                self.finishValue();
                return self.stepDelimiterAfterValue(b, schema, force_close);
            },
            .in_num_dot => {
                if (b >= '0' and b <= '9') {
                    self.num_digits = 1;
                    self.kind = .in_num_frac;
                    return true;
                }
                return false;
            },
            .in_num_frac => {
                if (!force_close and self.num_digits < MAX_NUM_DIGITS and b >= '0' and b <= '9') {
                    self.num_digits += 1;
                    return true;
                }
                if (!force_close and (b == 'e' or b == 'E')) {
                    self.num_digits = 0;
                    self.kind = .in_num_exp;
                    return true;
                }
                if (self.depth == 0) return false;
                self.finishValue();
                return self.stepDelimiterAfterValue(b, schema, force_close);
            },
            .in_num_exp => {
                if (b == '+' or b == '-') {
                    self.num_digits = 0;
                    self.kind = .in_num_exp_sign;
                    return true;
                }
                if (b >= '0' and b <= '9') {
                    self.num_digits = 1;
                    self.kind = .in_num_exp_digits;
                    return true;
                }
                return false;
            },
            .in_num_exp_sign => {
                if (b >= '0' and b <= '9') {
                    self.num_digits = 1;
                    self.kind = .in_num_exp_digits;
                    return true;
                }
                return false;
            },
            .in_num_exp_digits => {
                if (!force_close and self.num_digits < 3 and b >= '0' and b <= '9') {
                    self.num_digits += 1;
                    return true;
                }
                if (self.depth == 0) return false;
                self.finishValue();
                return self.stepDelimiterAfterValue(b, schema, force_close);
            },
            .in_lit => {
                const target = self.lit_kind.text();
                if (self.lit_pos < target.len and b == target[self.lit_pos]) {
                    self.lit_pos += 1;
                    if (self.lit_pos == target.len) {
                        self.finishValue();
                    }
                    return true;
                }
                return false;
            },
            .in_enum => {
                const node = nodeFromOptionalSchema(schema, self.cur_schema_id);
                const cur = self.enum_buf[0..self.enum_len];
                var can_extend = false;
                var exact_after_extend = false;
                var longer_after_extend = false;
                for (node.enum_literals) |lit| {
                    if (lit.len > cur.len and std.mem.eql(u8, lit[0..cur.len], cur) and lit[cur.len] == b) {
                        can_extend = true;
                        if (lit.len == cur.len + 1) {
                            exact_after_extend = true;
                        } else {
                            longer_after_extend = true;
                        }
                    }
                }
                if (can_extend and self.enum_len < MAX_ENUM_BYTES) {
                    self.enum_buf[self.enum_len] = b;
                    self.enum_len += 1;
                    if (exact_after_extend and !longer_after_extend) {
                        self.finishValue();
                    }
                    return true;
                }
                // Check if `cur` was already a complete enum literal and `b` is a legal delimiter.
                var cur_is_exact = false;
                for (node.enum_literals) |lit| {
                    if (std.mem.eql(u8, lit, cur)) {
                        cur_is_exact = true;
                        break;
                    }
                }
                if (cur_is_exact and self.depth > 0) {
                    self.finishValue();
                    return self.stepDelimiterAfterValue(b, schema, force_close);
                }
                return false;
            },
            .after_val => {
                return self.stepDelimiterAfterValue(b, schema, force_close);
            },
        }
    }

    fn stepKeyByte(
        self: *JsonState,
        b: u8,
        schema: ?*const CompiledSchema,
        force_close: bool,
    ) bool {
        if (self.depth == 0) return false;
        const frame = &self.stack[self.depth - 1];
        const obj_node = nodeFromOptionalSchema(schema, frame.schema_id);
        const cur = self.key_buf[0..self.key_len];
        const missing_req = obj_node.required_mask & ~frame.seen_props_mask;

        // Only restrict to unseen required keys when starting a new key (`key_len == 0`) or
        // when the in-progress key prefix can still match an unseen required key; otherwise,
        // if `force_close` flipped mid-way through an optional/additional key, let it finish!
        var can_match_missing_req = false;
        if (force_close and missing_req != 0) {
            if (self.key_len == 0) {
                can_match_missing_req = true;
            } else {
                for (obj_node.props, 0..) |p, idx| {
                    const bit = @as(u64, 1) << @intCast(idx);
                    if ((frame.seen_props_mask & bit) != 0) continue;
                    if ((obj_node.required_mask & bit) == 0) continue;
                    if (p.name.len >= cur.len and std.mem.eql(u8, p.name[0..cur.len], cur)) {
                        can_match_missing_req = true;
                        break;
                    }
                }
            }
        }
        const restrict_to_required = force_close and can_match_missing_req;
        const restrict_to_known = restrict_to_required or !obj_node.additional_props_allowed;

        if (restrict_to_known) {
            if (b == '"') {
                for (obj_node.props, 0..) |p, idx| {
                    const bit = @as(u64, 1) << @intCast(idx);
                    if ((frame.seen_props_mask & bit) != 0) continue;
                    if (restrict_to_required and (obj_node.required_mask & bit) == 0) continue;
                    if (std.mem.eql(u8, p.name, cur)) {
                        frame.seen_props_mask |= bit;
                        self.cur_schema_id = p.schema_id;
                        self.ws_run = 0;
                        self.is_key_string = false;
                        self.kind = .expect_colon;
                        return true;
                    }
                }
                return false;
            }
            if (b < 0x20 or b == '\\' or self.key_len >= MAX_KEY_BYTES) return false;
            for (obj_node.props, 0..) |p, idx| {
                const bit = @as(u64, 1) << @intCast(idx);
                if ((frame.seen_props_mask & bit) != 0) continue;
                if (restrict_to_required and (obj_node.required_mask & bit) == 0) continue;
                if (p.name.len > cur.len and std.mem.eql(u8, p.name[0..cur.len], cur) and p.name[cur.len] == b) {
                    self.key_buf[self.key_len] = b;
                    self.key_len += 1;
                    self.str_len += 1;
                    return true;
                }
            }
            return false;
        }

        // Unconstrained key (`additionalProperties` allowed).
        if (b == '"') {
            if (self.str_len == self.key_len) {
                if (obj_node.findPropIndex(cur)) |idx| {
                    frame.seen_props_mask |= (@as(u64, 1) << @intCast(idx));
                    self.cur_schema_id = obj_node.props[idx].schema_id;
                } else {
                    self.cur_schema_id = obj_node.additional_props_schema;
                }
            } else {
                self.cur_schema_id = obj_node.additional_props_schema;
            }
            self.ws_run = 0;
            self.is_key_string = false;
            self.kind = .expect_colon;
            return true;
        }
        if (force_close or self.str_len >= MAX_STRING_BYTES) return false;
        if (b < 0x20) return false;
        if (b == '\\') {
            self.str_len += 1;
            self.kind = .in_escape;
            return true;
        }
        if (self.key_len < MAX_KEY_BYTES) {
            self.key_buf[self.key_len] = b;
            self.key_len += 1;
        }
        self.str_len += 1;
        return true;
    }

    fn startValue(
        self: *JsonState,
        b: u8,
        schema: ?*const CompiledSchema,
        force_close: bool,
    ) bool {
        self.ws_run = 0;
        const node = nodeFromOptionalSchema(schema, self.cur_schema_id);

        // Enum / const override takes precedence.
        if (node.enum_literals.len > 0) {
            var matched = false;
            var exact = false;
            var longer = false;
            for (node.enum_literals) |lit| {
                if (lit.len > 0 and lit[0] == b) {
                    matched = true;
                    if (lit.len == 1) exact = true else longer = true;
                }
            }
            if (!matched) return false;
            self.enum_buf[0] = b;
            self.enum_len = 1;
            if (exact and !longer) {
                self.finishValue();
            } else {
                self.kind = .in_enum;
            }
            return true;
        }

        // Under `force_close`, emit the smallest schema-valid value for this node.
        if (force_close) {
            if (node.types.allowsNumber() and b == '0') {
                self.is_integer_only = node.types.integer and !node.types.number;
                self.kind = .in_num_zero;
                return true;
            }
            if (node.types.null_type and b == 'n') {
                self.lit_kind = .lit_null;
                self.lit_pos = 1;
                self.kind = .in_lit;
                return true;
            }
            if (node.types.boolean and b == 't') {
                self.lit_kind = .lit_true;
                self.lit_pos = 1;
                self.kind = .in_lit;
                return true;
            }
            if (node.types.string and b == '"') {
                self.is_key_string = false;
                self.str_len = 0;
                self.kind = .in_string;
                return true;
            }
            if (node.types.array and b == '[' and self.depth < MAX_JSON_DEPTH) {
                self.stack[self.depth] = .{
                    .kind = .array,
                    .schema_id = self.cur_schema_id,
                    .elem_count = 0,
                };
                self.depth += 1;
                self.kind = .expect_arr_val_or_close;
                return true;
            }
            if (node.types.object and b == '{' and self.depth < MAX_JSON_DEPTH) {
                self.stack[self.depth] = .{
                    .kind = .object,
                    .schema_id = self.cur_schema_id,
                    .seen_props_mask = 0,
                };
                self.depth += 1;
                self.kind = .expect_key_or_obj_close;
                return true;
            }
            return false;
        }

        switch (b) {
            '{' => {
                if (!node.types.object or self.depth >= MAX_JSON_DEPTH) return false;
                self.stack[self.depth] = .{
                    .kind = .object,
                    .schema_id = self.cur_schema_id,
                    .seen_props_mask = 0,
                };
                self.depth += 1;
                self.kind = .expect_key_or_obj_close;
                return true;
            },
            '[' => {
                if (!node.types.array or self.depth >= MAX_JSON_DEPTH) return false;
                self.stack[self.depth] = .{
                    .kind = .array,
                    .schema_id = self.cur_schema_id,
                    .elem_count = 0,
                };
                self.depth += 1;
                self.kind = .expect_arr_val_or_close;
                return true;
            },
            '"' => {
                if (!node.types.string) return false;
                self.is_key_string = false;
                self.str_len = 0;
                self.kind = .in_string;
                return true;
            },
            '-' => {
                if (!node.types.allowsNumber()) return false;
                self.is_integer_only = node.types.integer and !node.types.number;
                self.num_digits = 0;
                self.kind = .in_num_sign;
                return true;
            },
            '0' => {
                if (!node.types.allowsNumber()) return false;
                self.is_integer_only = node.types.integer and !node.types.number;
                self.num_digits = 1;
                self.kind = .in_num_zero;
                return true;
            },
            '1'...'9' => {
                if (!node.types.allowsNumber()) return false;
                self.is_integer_only = node.types.integer and !node.types.number;
                self.num_digits = 1;
                self.kind = .in_num_int;
                return true;
            },
            't' => {
                if (!node.types.boolean) return false;
                self.lit_kind = .lit_true;
                self.lit_pos = 1;
                self.kind = .in_lit;
                return true;
            },
            'f' => {
                if (!node.types.boolean) return false;
                self.lit_kind = .lit_false;
                self.lit_pos = 1;
                self.kind = .in_lit;
                return true;
            },
            'n' => {
                if (!node.types.null_type) return false;
                self.lit_kind = .lit_null;
                self.lit_pos = 1;
                self.kind = .in_lit;
                return true;
            },
            else => return false,
        }
    }

    pub const AllowedFirstBytesResult = struct {
        mask: [256]bool,
        effective_force_close: bool,
    };

    pub fn allowedFirstBytes(self: *const JsonState, force_close: bool) [256]bool {
        return self.allowedFirstBytesWithSchema(null, force_close);
    }

    pub fn allowedFirstBytesWithSchema(
        self: *const JsonState,
        schema: ?*const CompiledSchema,
        force_close: bool,
    ) [256]bool {
        return self.allowedFirstBytesDetailed(schema, force_close).mask;
    }

    pub fn allowedFirstBytesDetailed(
        self: *const JsonState,
        schema: ?*const CompiledSchema,
        force_close: bool,
    ) AllowedFirstBytesResult {
        var mask: [256]bool = @splat(false);
        var any = false;
        var tmp: JsonState = undefined;
        for (0..256) |b| {
            copyJsonStateFast(&tmp, self);
            if (tmp.stepByteWithSchema(@intCast(b), schema, force_close)) {
                mask[b] = true;
                any = true;
            }
        }
        // Invariant guard: if `force_close` left zero legal bytes on a non-terminal state,
        // relax `force_close` so every reachable non-terminal state admits >= 1 legal byte.
        if (!any and force_close and self.kind != .done) {
            for (0..256) |b| {
                copyJsonStateFast(&tmp, self);
                if (tmp.stepByteWithSchema(@intCast(b), schema, false)) {
                    mask[b] = true;
                }
            }
            return .{ .mask = mask, .effective_force_close = false };
        }
        return .{ .mask = mask, .effective_force_close = force_close };
    }
};

/// Copies only the live active fields of `JsonState` (~32–64 bytes vs ~512 bytes full struct copy).
inline fn copyJsonStateFast(dst: *JsonState, src: *const JsonState) void {
    dst.kind = src.kind;
    dst.depth = src.depth;
    dst.cur_schema_id = src.cur_schema_id;
    dst.is_key_string = src.is_key_string;
    dst.is_integer_only = src.is_integer_only;
    dst.str_len = src.str_len;
    dst.num_digits = src.num_digits;
    dst.ws_run = src.ws_run;
    dst.unicode_rem = src.unicode_rem;
    dst.unicode_first_is_d = src.unicode_first_is_d;
    dst.lit_kind = src.lit_kind;
    dst.lit_pos = src.lit_pos;
    dst.key_len = src.key_len;
    dst.enum_len = src.enum_len;
    if (src.depth > 0) {
        @memcpy(dst.stack[0..src.depth], src.stack[0..src.depth]);
    }
    if (src.is_key_string and src.key_len > 0) {
        @memcpy(dst.key_buf[0..src.key_len], src.key_buf[0..src.key_len]);
    }
    if (src.kind == .in_enum and src.enum_len > 0) {
        @memcpy(dst.enum_buf[0..src.enum_len], src.enum_buf[0..src.enum_len]);
    }
}

pub const ConstraintMode = enum {
    /// No masking unless a `<tool_call>` tag is emitted, in which case the JSON payload
    /// inside `<tool_call>...</tool_call>` is constrained to a valid tool call.
    tool_call_auto,
    /// Forces the entire response to be a single valid JSON object (`response_format: json_object`).
    json_object,
    /// Forces the entire response to match a compiled JSON Schema (`response_format: json_schema`).
    json_schema,
    /// Forces a valid `<tool_call>\n{"name": "<declared_tool>", "arguments": {...}}\n</tool_call>`.
    tool_call_required,
};

pub const ToolConstraintSpec = struct {
    name: []const u8,
    parameters_json: ?[]const u8 = null,
};

pub const MaskOptions = struct {
    /// Root JSON Schema string for `.json_schema` mode.
    root_schema_json: ?[]const u8 = null,
    /// Declared tools (with optional per-tool `parameters_json` schemas) for tool-call modes.
    tools: []const ToolConstraintSpec = &.{},
    /// Seeded strictly from `formatted.prompt_opened_think` (NEVER from request `enable_thinking`).
    prompt_opened_think: bool = false,
    /// When true (and `!prompt_opened_think`), allows the model to emit a `<think>...</think>`
    /// or `<|channel>thought...<channel|>` reasoning block BEFORE constrained JSON / tool-call output.
    allow_think_prefix: bool = false,
};

const MaskPhase = enum(u8) {
    /// Inside `<think>...</think>` or `<|channel>thought...<channel|>`: unconstrained reasoning.
    in_think,
    free_text,
    literal_open,
    match_tool_name,
    literal_args_prefix,
    json_body,
    literal_close,
    expect_stop,
};

const LITERAL_TOOL_OPEN = "<tool_call>\n{\"name\": \"";
const LITERAL_AUTO_JSON_OPEN = "{\"name\": \"";
const LITERAL_ARGS_PREFIX = "\", \"arguments\": ";
const LITERAL_TOOL_CLOSE = "}\n</tool_call>";

const THINK_OPEN = "<think>";
const THINK_CLOSE = "</think>";
const GEMMA_THOUGHT_OPEN = "<|channel>thought";
const GEMMA_THOUGHT_CLOSE = "<channel|>";

const OwnedToolSpec = struct {
    name: []u8,
    args_schema: ?CompiledSchema = null,

    fn deinit(self: *OwnedToolSpec, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        if (self.args_schema) |*s| s.deinit();
    }
};

const MaskState = struct {
    phase: MaskPhase = .free_text,
    literal_pos: u16 = 0,
    using_auto_open: bool = false,
    name_len: u16 = 0,
    name_buf: [128]u8 = @splat(0),
    matched_tool_idx: ?u8 = null,
    json: JsonState = JsonState.initObject(),

    fn currentLiteral(self: *const MaskState) []const u8 {
        return switch (self.phase) {
            .literal_open => if (self.using_auto_open) LITERAL_AUTO_JSON_OPEN else LITERAL_TOOL_OPEN,
            .literal_args_prefix => LITERAL_ARGS_PREFIX,
            .literal_close => LITERAL_TOOL_CLOSE,
            else => "",
        };
    }

    fn activeSchema(
        self: *const MaskState,
        mode: ConstraintMode,
        root_schema: ?*const CompiledSchema,
        tools: []const OwnedToolSpec,
    ) ?*const CompiledSchema {
        return switch (mode) {
            .json_schema => root_schema,
            .json_object => null,
            .tool_call_required, .tool_call_auto => blk: {
                if (self.matched_tool_idx) |idx| {
                    if (idx < tools.len) {
                        if (tools[idx].args_schema) |*s| break :blk s;
                    }
                }
                break :blk null;
            },
        };
    }

    fn stepByte(
        self: *MaskState,
        b: u8,
        mode: ConstraintMode,
        root_schema: ?*const CompiledSchema,
        tools: []const OwnedToolSpec,
        force_close: bool,
    ) bool {
        switch (self.phase) {
            .in_think, .free_text => return true,
            .expect_stop => return false,
            .literal_open => {
                if (self.using_auto_open and self.literal_pos == 0 and JsonState.isWs(b)) {
                    return true;
                }
                const lit = self.currentLiteral();
                if (self.literal_pos >= lit.len or b != lit[self.literal_pos]) return false;
                self.literal_pos += 1;
                if (self.literal_pos == lit.len) {
                    self.literal_pos = 0;
                    if (tools.len > 0) {
                        self.phase = .match_tool_name;
                        self.name_len = 0;
                        self.matched_tool_idx = null;
                    } else {
                        self.phase = .json_body;
                        self.json = JsonState.initObject();
                    }
                }
                return true;
            },
            .match_tool_name => {
                const cur = self.name_buf[0..self.name_len];
                var can_extend = false;
                for (tools) |t| {
                    if (t.name.len > cur.len and
                        std.mem.eql(u8, t.name[0..cur.len], cur) and
                        t.name[cur.len] == b)
                    {
                        can_extend = true;
                        break;
                    }
                }
                if (can_extend and self.name_len < self.name_buf.len) {
                    self.name_buf[self.name_len] = b;
                    self.name_len += 1;
                    return true;
                }
                if (b == LITERAL_ARGS_PREFIX[0]) {
                    for (tools, 0..) |t, idx| {
                        if (std.mem.eql(u8, t.name, cur)) {
                            self.matched_tool_idx = @intCast(idx);
                            self.phase = .literal_args_prefix;
                            self.literal_pos = 1;
                            return true;
                        }
                    }
                }
                return false;
            },
            .literal_args_prefix => {
                const lit = LITERAL_ARGS_PREFIX;
                if (self.literal_pos >= lit.len or b != lit[self.literal_pos]) return false;
                self.literal_pos += 1;
                if (self.literal_pos == lit.len) {
                    self.literal_pos = 0;
                    self.phase = .json_body;
                    const arg_schema = self.activeSchema(mode, root_schema, tools);
                    self.json = if (arg_schema) |s| JsonState.initWithSchema(s.root_id) else JsonState.initObject();
                }
                return true;
            },
            .json_body => {
                const schema = self.activeSchema(mode, root_schema, tools);
                if (!self.json.stepByteWithSchema(b, schema, force_close)) return false;
                if (self.json.kind == .done) {
                    switch (mode) {
                        .json_object, .json_schema => self.phase = .expect_stop,
                        .tool_call_required, .tool_call_auto => {
                            self.phase = .literal_close;
                            self.literal_pos = 0;
                        },
                    }
                }
                return true;
            },
            .literal_close => {
                const lit = LITERAL_TOOL_CLOSE;
                if (self.literal_pos >= lit.len or b != lit[self.literal_pos]) return false;
                self.literal_pos += 1;
                if (self.literal_pos == lit.len) {
                    self.literal_pos = 0;
                    self.phase = .expect_stop;
                }
                return true;
            },
        }
    }

    fn allowedFirstBytesDetailed(
        self: *const MaskState,
        mode: ConstraintMode,
        root_schema: ?*const CompiledSchema,
        tools: []const OwnedToolSpec,
        force_close: bool,
    ) JsonState.AllowedFirstBytesResult {
        switch (self.phase) {
            .json_body => {
                const schema = self.activeSchema(mode, root_schema, tools);
                return self.json.allowedFirstBytesDetailed(schema, force_close);
            },
            .in_think, .free_text => {
                return .{ .mask = @splat(true), .effective_force_close = force_close };
            },
            .expect_stop => {
                return .{ .mask = @splat(false), .effective_force_close = force_close };
            },
            .literal_open, .literal_args_prefix, .literal_close => {
                var mask: [256]bool = @splat(false);
                if (self.phase == .literal_open and self.using_auto_open and self.literal_pos == 0) {
                    mask[' '] = true;
                    mask['\t'] = true;
                    mask['\n'] = true;
                    mask['\r'] = true;
                }
                const lit = self.currentLiteral();
                if (self.literal_pos < lit.len) {
                    mask[lit[self.literal_pos]] = true;
                }
                return .{ .mask = mask, .effective_force_close = force_close };
            },
            .match_tool_name => {
                var mask: [256]bool = @splat(false);
                const cur = self.name_buf[0..self.name_len];
                for (tools) |t| {
                    if (t.name.len > cur.len and
                        std.mem.eql(u8, t.name[0..cur.len], cur) and
                        self.name_len < self.name_buf.len)
                    {
                        mask[t.name[cur.len]] = true;
                    } else if (std.mem.eql(u8, t.name, cur)) {
                        mask[LITERAL_ARGS_PREFIX[0]] = true;
                    }
                }
                return .{ .mask = mask, .effective_force_close = force_close };
            },
        }
    }

    /// Optional exact expected next byte for deterministic literal phases (accelerates
    /// 2nd-byte pruning across 128K–152K vocabularies).
    fn exactNextTwoBytes(self: *const MaskState) ?[2]u8 {
        switch (self.phase) {
            .literal_open, .literal_args_prefix, .literal_close => {
                if (self.phase == .literal_open and self.literal_pos == 0) return null;
                const lit = self.currentLiteral();
                if (self.literal_pos + 1 < lit.len) {
                    return .{ lit[self.literal_pos], lit[self.literal_pos + 1] };
                }
                return null;
            },
            .json_body => {
                if (self.json.kind == .in_lit) {
                    const lit = self.json.lit_kind.text();
                    if (self.json.lit_pos + 1 < lit.len) {
                        return .{ lit[self.json.lit_pos], lit[self.json.lit_pos + 1] };
                    }
                }
                return null;
            },
            else => return null,
        }
    }
};

/// Copies only the live active fields of `MaskState` (~40–80 bytes vs ~640 bytes full struct copy).
inline fn copyMaskStateFast(dst: *MaskState, src: *const MaskState) void {
    dst.phase = src.phase;
    dst.literal_pos = src.literal_pos;
    dst.using_auto_open = src.using_auto_open;
    dst.name_len = src.name_len;
    dst.matched_tool_idx = src.matched_tool_idx;
    if (src.phase == .match_tool_name and src.name_len > 0) {
        @memcpy(dst.name_buf[0..src.name_len], src.name_buf[0..src.name_len]);
    }
    if (src.phase == .json_body) {
        copyJsonStateFast(&dst.json, &src.json);
    }
}

const MAX_TRIE_DEPTH: usize = 32;

/// Stateful per-request constrained JSON / JSON Schema / tool-call logit processor
/// with reasoning-aware `<think>...</think>` and `<|channel>thought...<channel|>` transitions.
/// Hooks cleanly into `generation.LogitProcessor`.
pub const ConstrainedJsonMask = struct {
    allocator: std.mem.Allocator,
    vocab: *const VocabByteTable,
    mode: ConstraintMode,
    root_schema: ?CompiledSchema = null,
    tools: []OwnedToolSpec,
    max_tokens: usize,
    tokens_emitted: usize = 0,
    state: MaskState,
    allow_think_prefix: bool = false,
    saw_payload_byte: bool = false,
    think_close_is_gemma: bool = false,
    think_prefix_diverged: bool = false,
    think_open_buf: [32]u8 = @splat(0),
    think_open_len: usize = 0,
    tail_buf: [32]u8 = @splat(0),
    tail_len: usize = 0,
    allowed_bits: []u64,
    trie_states: []MaskState,

    /// Full schema-aware & reasoning-aware initializer.
    pub fn initWithOptions(
        allocator: std.mem.Allocator,
        vocab: *const VocabByteTable,
        mode: ConstraintMode,
        opts: MaskOptions,
        max_tokens: usize,
    ) SchemaCompileError!ConstrainedJsonMask {
        var root_schema: ?CompiledSchema = null;
        errdefer if (root_schema) |*rs| rs.deinit();
        if (mode == .json_schema) {
            if (opts.root_schema_json) |sj| {
                root_schema = try CompiledSchema.compileJson(allocator, sj);
            } else {
                root_schema = try CompiledSchema.initAnyObject(allocator);
            }
        }

        const count: usize = @min(opts.tools.len, MAX_DECLARED_TOOLS);
        const owned_tools = try allocator.alloc(OwnedToolSpec, count);
        var inited: usize = 0;
        errdefer {
            for (owned_tools[0..inited]) |*t| t.deinit(allocator);
            allocator.free(owned_tools);
        }
        for (0..count) |i| {
            const name_dup = try allocator.dupe(u8, opts.tools[i].name);
            errdefer allocator.free(name_dup);
            var arg_schema: ?CompiledSchema = null;
            if (opts.tools[i].parameters_json) |pj| {
                const trimmed = std.mem.trim(u8, pj, " \t\r\n");
                if (trimmed.len > 2 and !std.mem.eql(u8, trimmed, "{}")) {
                    if (CompiledSchema.compileJson(allocator, trimmed)) |compiled| {
                        var cs = compiled;
                        // OpenAI function-calling arguments MUST be a JSON object; enforce
                        // `OBJECT_ONLY` at root so malformed/non-object tool schemas never deadlock.
                        if (cs.root_id < cs.nodes.len) {
                            cs.nodes[cs.root_id].types = SchemaTypeMask.OBJECT_ONLY;
                            cs.nodes[cs.root_id].enum_literals = &.{};
                        }
                        arg_schema = cs;
                    } else |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => {},
                    }
                }
            }
            owned_tools[i] = .{
                .name = name_dup,
                .args_schema = arg_schema,
            };
            inited += 1;
        }

        const bit_words = (vocab.vocab_size + 63) / 64;
        const allowed_bits = try allocator.alloc(u64, bit_words);
        errdefer allocator.free(allowed_bits);
        @memset(allowed_bits, 0);

        const trie_states = try allocator.alloc(MaskState, MAX_TRIE_DEPTH);
        errdefer allocator.free(trie_states);

        const init_state: MaskState = if (opts.prompt_opened_think)
            .{ .phase = .in_think }
        else
            postThinkStartState(mode, if (root_schema) |*rs| rs else null, owned_tools);

        return .{
            .allocator = allocator,
            .vocab = vocab,
            .mode = mode,
            .root_schema = root_schema,
            .tools = owned_tools,
            .max_tokens = max_tokens,
            .state = init_state,
            .allow_think_prefix = opts.allow_think_prefix,
            .allowed_bits = allowed_bits,
            .trie_states = trie_states,
        };
    }

    pub fn deinit(self: *ConstrainedJsonMask) void {
        if (self.root_schema) |*rs| rs.deinit();
        for (self.tools) |*t| t.deinit(self.allocator);
        self.allocator.free(self.tools);
        self.allocator.free(self.allowed_bits);
        self.allocator.free(self.trie_states);
        self.root_schema = null;
        self.tools = &.{};
        self.allowed_bits = &.{};
        self.trie_states = &.{};
    }

    fn postThinkStartState(
        mode: ConstraintMode,
        root_schema: ?*const CompiledSchema,
        tools: []const OwnedToolSpec,
    ) MaskState {
        return switch (mode) {
            .json_object => .{
                .phase = .json_body,
                .json = JsonState.initObject(),
            },
            .json_schema => .{
                .phase = .json_body,
                .json = JsonState.initWithSchema(if (root_schema) |rs| rs.root_id else SCHEMA_ANY_OBJ_ID),
            },
            .tool_call_required => if (tools.len > 0) .{
                .phase = .literal_open,
                .using_auto_open = false,
            } else .{
                .phase = .json_body,
                .json = JsonState.initObject(),
            },
            .tool_call_auto => .{
                .phase = .free_text,
            },
        };
    }

    pub fn logitProcessor(self: *ConstrainedJsonMask) generation.LogitProcessor {
        return .{
            .ctx = @ptrCast(self),
            .process_fn = applyCallback,
            .on_token_fn = onTokenCallback,
        };
    }

    pub fn isComplete(self: *const ConstrainedJsonMask) bool {
        return self.state.phase == .expect_stop;
    }

    pub fn isInThinkBlock(self: *const ConstrainedJsonMask) bool {
        return self.state.phase == .in_think;
    }

    fn shouldForceClose(self: *const ConstrainedJsonMask) bool {
        if (self.max_tokens == 0) return false;
        const rem = self.max_tokens -| self.tokens_emitted;
        const json_overhead: usize = @as(usize, self.state.json.depth) + 8;
        const close_reserve: usize = switch (self.mode) {
            .json_object, .json_schema => json_overhead,
            .tool_call_required, .tool_call_auto => json_overhead + LITERAL_TOOL_CLOSE.len + 2,
        };
        return rem <= close_reserve;
    }

    fn applyCallback(ctx: *anyopaque, logits: []f32) void {
        const self: *ConstrainedJsonMask = @ptrCast(@alignCast(ctx));
        self.applyMask(logits);
    }

    fn onTokenCallback(ctx: *anyopaque, token: u32) void {
        const self: *ConstrainedJsonMask = @ptrCast(@alignCast(ctx));
        self.advanceToken(token);
    }

    fn allowStopTokensOnly(self: *const ConstrainedJsonMask, logits: []f32, n: usize) void {
        if (self.vocab.specials.primaryStopTokenId()) |primary_id| {
            if (primary_id < n) {
                const saved = logits[primary_id];
                @memset(logits[0..n], -std.math.inf(f32));
                logits[primary_id] = saved;
                return;
            }
        }
        const stops = [_]?u32{
            self.vocab.specials.im_end,
            self.vocab.specials.eot_id,
            self.vocab.specials.eos,
            self.vocab.specials.endoftext,
        };
        var any_stop = false;
        for (stops) |maybe_id| {
            if (maybe_id) |sid| {
                if (sid < n) {
                    any_stop = true;
                    break;
                }
            }
        }
        if (!any_stop) return;
        var saved: [4]f32 = @splat(0.0);
        for (stops, 0..) |maybe_id, idx| {
            if (maybe_id) |sid| {
                if (sid < n) saved[idx] = logits[sid];
            }
        }
        @memset(logits[0..n], -std.math.inf(f32));
        for (stops, 0..) |maybe_id, idx| {
            if (maybe_id) |sid| {
                if (sid < n) logits[sid] = saved[idx];
            }
        }
    }

    inline fn markAllowedBit(self: *ConstrainedJsonMask, tid: u32) bool {
        const w = tid >> 6;
        const bit: u64 = @as(u64, 1) << @intCast(tid & 63);
        const was_set = (self.allowed_bits[w] & bit) != 0;
        self.allowed_bits[w] |= bit;
        return !was_set;
    }

    /// Masks illegal next-token logits to `-inf` in-place.
    /// Deadlock-safe: guarantees every reachable non-terminal state admits >= 1 legal byte
    /// and never masks all logits to `-inf`.
    pub fn applyMask(self: *ConstrainedJsonMask, logits: []f32) void {
        if (self.state.phase == .free_text or self.state.phase == .in_think) return;

        const n: usize = @min(logits.len, self.vocab.vocab_size);
        if (n == 0) return;

        if (self.state.phase == .expect_stop) {
            self.allowStopTokensOnly(logits, n);
            return;
        }

        const root_ptr: ?*const CompiledSchema = if (self.root_schema) |*rs| rs else null;
        const active_schema = self.state.activeSchema(self.mode, root_ptr, self.tools);
        const requested_force_close = self.shouldForceClose();
        const first_res = self.state.allowedFirstBytesDetailed(self.mode, root_ptr, self.tools, requested_force_close);
        const first_ok = first_res.mask;
        const force_close = first_res.effective_force_close;
        const exact_two = self.state.exactNextTwoBytes();

        const n_words = (n + 63) / 64;
        @memset(self.allowed_bits[0..n_words], 0);
        var allowed_count: usize = 0;

        // If currently partway through a multi-token `<think>` / `<|channel>thought` opener,
        // allow tokens extending that opener (and block JSON fallback once diverged from JSON/tool).
        const in_think_prefix = self.think_open_len > 0;
        const can_open_think = self.allow_think_prefix and (!self.saw_payload_byte or in_think_prefix);
        const allow_json_path = !self.think_prefix_diverged;

        // Fast-path check for plain JSON string value interior tokens (no key/enum/force_close).
        const active_node = if (self.state.phase == .json_body)
            nodeFromOptionalSchema(active_schema, self.state.json.cur_schema_id)
        else
            &DEFAULT_ANY_NODES[SCHEMA_ANY_ID];
        const effective_str_max: usize = @min(@as(usize, active_node.max_length), MAX_STRING_BYTES);
        const fast_plain_str = (allow_json_path and
            self.state.phase == .json_body and
            self.state.json.kind == .in_string and
            !self.state.json.is_key_string and
            !force_close);

        // If a root-level number or enum literal is already complete, allow stop tokens too.
        if (allow_json_path and
            self.state.phase == .json_body and
            (self.mode == .json_object or self.mode == .json_schema) and
            (self.state.json.isRootNumberComplete() or self.state.json.isRootEnumComplete(active_schema)))
        {
            const stops = [_]?u32{
                self.vocab.specials.im_end,
                self.vocab.specials.eot_id,
                self.vocab.specials.eos,
                self.vocab.specials.endoftext,
            };
            for (stops) |maybe_id| {
                if (maybe_id) |sid| {
                    if (sid < n and self.markAllowedBit(sid)) {
                        allowed_count += 1;
                    }
                }
            }
        }

        const cur_think_prefix = self.think_open_buf[0..self.think_open_len];

        // Allow matching non-stop special think/tool control tokens (e.g. `special: true`
        // `<think>`, `<|channel>thought`, `<tool_call>`, `</tool_call>` in HF tokenizers).
        if (self.vocab.special_tag_ids.len > 0 and
            (can_open_think or (allow_json_path and (self.state.phase == .literal_open or self.state.phase == .literal_close))))
        {
            for (self.vocab.special_tag_ids) |tid| {
                if (tid >= n) continue;
                const sbytes = self.vocab.tokenBytes(tid);
                if (sbytes.len == 0) continue;
                if (can_open_think and thinkOpenerCanAcceptBytes(cur_think_prefix, sbytes)) {
                    if (self.markAllowedBit(tid)) allowed_count += 1;
                    continue;
                }
                if (allow_json_path and (self.state.phase == .literal_open or self.state.phase == .literal_close)) {
                    var tmp = self.state;
                    var ok = true;
                    for (sbytes) |ch| {
                        if (!tmp.stepByte(ch, self.mode, root_ptr, self.tools, force_close)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok and self.markAllowedBit(tid)) {
                        allowed_count += 1;
                    }
                }
            }
        }

        // Pre-seed trie root state once; lexicographically sorted buckets share incremental
        // DFA states across common prefixes and skip dead subtrees with zero state copies.
        copyMaskStateFast(&self.trie_states[0], &self.state);
        var trie_prefix: [MAX_TRIE_DEPTH]u8 = undefined;
        var trie_len: usize = 0;
        var trie_valid_len: usize = 0;
        var trie_dead_len: ?usize = null;

        for (0..256) |b_idx| {
            const b: u8 = @intCast(b_idx);
            const ok_json_first = allow_json_path and first_ok[b_idx];
            const ok_think_first = can_open_think and thinkOpenerCanAcceptFirstByte(cur_think_prefix, b);
            if (!ok_json_first and !ok_think_first) continue;

            if (ok_json_first) {
                copyMaskStateFast(&self.trie_states[1], &self.trie_states[0]);
                const b_ok = self.trie_states[1].stepByte(b, self.mode, root_ptr, self.tools, force_close);
                trie_prefix[0] = b;
                trie_len = 1;
                if (b_ok) {
                    trie_valid_len = 1;
                    trie_dead_len = null;
                } else {
                    trie_valid_len = 0;
                    trie_dead_len = 1;
                }
            }

            const bucket = self.vocab.bucket(b);
            for (bucket) |tid| {
                if (tid >= n) continue;
                const f = self.vocab.flags[tid];
                if (!f.is_valid_utf8) continue;

                const tlen: usize = self.vocab.lengths[tid];

                // 1-byte token fast path: `first_ok[b]` already proved this byte is legal!
                if (tlen == 1 and (ok_json_first or ok_think_first)) {
                    self.allowed_bits[tid >> 6] |= (@as(u64, 1) << @intCast(tid & 63));
                    allowed_count += 1;
                    continue;
                }

                // 2-byte deterministic literal pruning (avoids copying MaskState).
                if (exact_two) |two| {
                    if (!ok_think_first and tlen >= 2 and self.vocab.second_bytes[tid] != two[1]) {
                        continue;
                    }
                }

                // Plain string interior fast path (O(1) per token).
                if (fast_plain_str and f.is_plain_str_body and @as(usize, self.state.json.str_len) + tlen <= effective_str_max) {
                    self.allowed_bits[tid >> 6] |= (@as(u64, 1) << @intCast(tid & 63));
                    allowed_count += 1;
                    continue;
                }

                const bytes = self.vocab.tokenBytes(tid);

                // Allow `<think>` / `<|channel>thought` opener prefix/completion before payload begins.
                if (ok_think_first and thinkOpenerCanAcceptBytes(cur_think_prefix, bytes)) {
                    self.allowed_bits[tid >> 6] |= (@as(u64, 1) << @intCast(tid & 63));
                    allowed_count += 1;
                    continue;
                }

                if (!ok_json_first) continue;

                // Reuse cached trie prefix states and reject tokens matching a known-dead prefix in O(1).
                const max_lcp = @min(trie_len, bytes.len);
                var lcp: usize = 1;
                while (lcp < max_lcp and trie_prefix[lcp] == bytes[lcp]) : (lcp += 1) {}

                if (trie_dead_len) |dl| {
                    if (lcp >= dl) continue;
                }

                var cur_depth = @min(lcp, trie_valid_len);
                var ok = true;
                while (cur_depth < bytes.len and cur_depth + 1 < MAX_TRIE_DEPTH) {
                    copyMaskStateFast(&self.trie_states[cur_depth + 1], &self.trie_states[cur_depth]);
                    const ch = bytes[cur_depth];
                    trie_prefix[cur_depth] = ch;
                    if (!self.trie_states[cur_depth + 1].stepByte(ch, self.mode, root_ptr, self.tools, force_close)) {
                        trie_len = cur_depth + 1;
                        trie_valid_len = cur_depth;
                        trie_dead_len = cur_depth + 1;
                        ok = false;
                        break;
                    }
                    cur_depth += 1;
                }

                if (ok) {
                    trie_len = cur_depth;
                    trie_valid_len = cur_depth;
                    trie_dead_len = null;

                    if (cur_depth < bytes.len) {
                        var overflow: MaskState = undefined;
                        copyMaskStateFast(&overflow, &self.trie_states[cur_depth]);
                        for (bytes[cur_depth..]) |ch| {
                            if (!overflow.stepByte(ch, self.mode, root_ptr, self.tools, force_close)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }

                if (ok) {
                    self.allowed_bits[tid >> 6] |= (@as(u64, 1) << @intCast(tid & 63));
                    allowed_count += 1;
                }
            }
        }

        // Strict deadlock guard: never mask all logits to -inf.
        if (allowed_count == 0) return;

        const neg_inf = -std.math.inf(f32);
        const full_words = n / 64;
        for (0..full_words) |wi| {
            const w = self.allowed_bits[wi];
            if (w == ~@as(u64, 0)) continue;
            const base = wi * 64;
            if (w == 0) {
                @memset(logits[base .. base + 64], neg_inf);
                continue;
            }
            var inv = ~w;
            while (inv != 0) {
                const bit: usize = @ctz(inv);
                logits[base + bit] = neg_inf;
                inv &= inv - 1;
            }
        }
        const rem_start = full_words * 64;
        if (rem_start < n) {
            const rem_bits = n - rem_start;
            const valid_mask: u64 = (@as(u64, 1) << @intCast(rem_bits)) - 1;
            var inv = (~self.allowed_bits[full_words]) & valid_mask;
            while (inv != 0) {
                const bit: usize = @ctz(inv);
                logits[rem_start + bit] = neg_inf;
                inv &= inv - 1;
            }
        }
    }

    fn thinkOpenerCanAcceptFirstByte(prefix: []const u8, b: u8) bool {
        if (prefix.len == 0) return b == '<';
        if (prefix.len < THINK_OPEN.len and std.mem.eql(u8, THINK_OPEN[0..prefix.len], prefix) and THINK_OPEN[prefix.len] == b) {
            return true;
        }
        if (prefix.len < GEMMA_THOUGHT_OPEN.len and std.mem.eql(u8, GEMMA_THOUGHT_OPEN[0..prefix.len], prefix) and GEMMA_THOUGHT_OPEN[prefix.len] == b) {
            return true;
        }
        return false;
    }

    fn thinkOpenerCanAcceptBytes(prefix: []const u8, bytes: []const u8) bool {
        if (bytes.len == 0) return false;
        const targets = [_][]const u8{ THINK_OPEN, GEMMA_THOUGHT_OPEN };
        for (targets) |target| {
            if (prefix.len > target.len) continue;
            if (!std.mem.eql(u8, target[0..prefix.len], prefix)) continue;
            const rem = target[prefix.len..];
            if (bytes.len <= rem.len) {
                if (std.mem.eql(u8, rem[0..bytes.len], bytes)) return true;
            } else {
                if (std.mem.startsWith(u8, bytes, rem)) return true;
            }
        }
        return false;
    }

    fn pushTailByte(self: *ConstrainedJsonMask, b: u8) []const u8 {
        if (self.tail_len == self.tail_buf.len) {
            std.mem.copyForwards(u8, self.tail_buf[0 .. self.tail_buf.len - 1], self.tail_buf[1..]);
            self.tail_buf[self.tail_buf.len - 1] = b;
        } else {
            self.tail_buf[self.tail_len] = b;
            self.tail_len += 1;
        }
        return self.tail_buf[0..self.tail_len];
    }

    /// Advances the constraint state machine after `token` has been sampled.
    pub fn advanceToken(self: *ConstrainedJsonMask, token: u32) void {
        self.tokens_emitted += 1;
        if (token >= self.vocab.vocab_size) return;
        const f = self.vocab.flags[token];
        // Skip only empty tokens and turn-ending stop tokens — NEVER skip non-stop special tags
        // like `<think>`, `</think>`, `<|channel>thought`, `<channel|>`, `<tool_call>`, `</tool_call>`!
        if (f.is_empty or self.vocab.specials.isStopTokenId(token)) return;

        const bytes = self.vocab.tokenBytes(token);
        const root_ptr: ?*const CompiledSchema = if (self.root_schema) |*rs| rs else null;

        // 1. Reasoning-aware `<think>` / `<|channel>thought` transition.
        if (self.state.phase == .in_think) {
            for (bytes, 0..) |b, byte_idx| {
                const tail = self.pushTailByte(b);
                const closed = (!self.think_close_is_gemma and std.mem.endsWith(u8, tail, THINK_CLOSE)) or
                    (self.think_close_is_gemma and std.mem.endsWith(u8, tail, GEMMA_THOUGHT_CLOSE)) or
                    std.mem.endsWith(u8, tail, THINK_CLOSE) or
                    std.mem.endsWith(u8, tail, GEMMA_THOUGHT_CLOSE);
                if (closed) {
                    self.tail_len = 0;
                    self.think_open_len = 0;
                    self.think_prefix_diverged = false;
                    self.saw_payload_byte = false;
                    self.state = postThinkStartState(self.mode, root_ptr, self.tools);
                    // Feed any remaining bytes in this token after the closing tag.
                    for (bytes[byte_idx + 1 ..]) |rb| {
                        if (self.state.phase == .free_text) {
                            const ftail = self.pushTailByte(rb);
                            if (std.mem.endsWith(u8, ftail, "<tool_call>")) {
                                self.state = .{
                                    .phase = .literal_open,
                                    .using_auto_open = true,
                                    .literal_pos = 0,
                                };
                                self.tail_len = 0;
                            }
                        } else {
                            if (!JsonState.isWs(rb)) self.saw_payload_byte = true;
                            if (!self.state.stepByte(rb, self.mode, root_ptr, self.tools, false)) break;
                        }
                    }
                    return;
                }
            }
            return;
        }

        // 2. Check if model is opening (or continuing a split) `<think>` or `<|channel>thought`
        //    block before the constrained payload begins.
        if (self.allow_think_prefix and (!self.saw_payload_byte or self.think_open_len > 0) and self.state.phase != .free_text) {
            const cur_prefix = self.think_open_buf[0..self.think_open_len];
            const probe = if (self.think_open_len == 0) std.mem.trimStart(u8, bytes, " \t\r\n") else bytes;
            if (probe.len > 0 and thinkOpenerCanAcceptBytes(cur_prefix, probe)) {
                const targets = [_][]const u8{ THINK_OPEN, GEMMA_THOUGHT_OPEN };
                for (targets, 0..) |target, t_idx| {
                    if (cur_prefix.len <= target.len and std.mem.eql(u8, target[0..cur_prefix.len], cur_prefix)) {
                        const rem = target[cur_prefix.len..];
                        if (std.mem.startsWith(u8, probe, rem)) {
                            // Opener completed!
                            self.state = .{ .phase = .in_think };
                            self.think_close_is_gemma = (t_idx == 1);
                            self.think_open_len = 0;
                            self.think_prefix_diverged = false;
                            self.tail_len = 0;
                            const close_tag = if (t_idx == 1) GEMMA_THOUGHT_CLOSE else THINK_CLOSE;
                            const after = probe[rem.len..];
                            for (after, 0..) |rb, ridx| {
                                const tail = self.pushTailByte(rb);
                                if (std.mem.endsWith(u8, tail, close_tag)) {
                                    self.tail_len = 0;
                                    self.saw_payload_byte = false;
                                    self.state = postThinkStartState(self.mode, root_ptr, self.tools);
                                    for (after[ridx + 1 ..]) |pb| {
                                        if (!JsonState.isWs(pb)) self.saw_payload_byte = true;
                                        if (!self.state.stepByte(pb, self.mode, root_ptr, self.tools, false)) break;
                                    }
                                    return;
                                }
                            }
                            return;
                        }
                    }
                }
                // Still a partial opener prefix (e.g. `<` or `<t` across token boundary).
                // Keep advancing `self.state` too ONLY if `self.state` also accepts it (e.g. `<t` for `<tool_call>`).
                // Once diverged from JSON/tool (`!json_also_ok`), lock `think_prefix_diverged = true` so
                // subsequent steps can only finish the think opener and never emit invalid `<th{...}`!
                const copy_len: usize = @min(probe.len, self.think_open_buf.len - self.think_open_len);
                @memcpy(self.think_open_buf[self.think_open_len .. self.think_open_len + copy_len], probe[0..copy_len]);
                self.think_open_len += copy_len;
                var tmp = self.state;
                var json_also_ok = true;
                for (bytes) |b| {
                    if (!tmp.stepByte(b, self.mode, root_ptr, self.tools, false)) {
                        json_also_ok = false;
                        break;
                    }
                }
                if (json_also_ok) {
                    self.state = tmp;
                    self.think_prefix_diverged = false;
                } else {
                    self.think_prefix_diverged = true;
                }
                return;
            } else {
                self.think_open_len = 0;
                self.think_prefix_diverged = false;
            }
        }

        // 3. Free-text auto tool-call watcher.
        if (self.state.phase == .free_text) {
            if (self.mode != .tool_call_auto or self.tools.len == 0) return;
            for (bytes, 0..) |b, byte_idx| {
                const tail = self.pushTailByte(b);
                if (std.mem.endsWith(u8, tail, "<tool_call>")) {
                    self.state = .{
                        .phase = .literal_open,
                        .using_auto_open = true,
                        .literal_pos = 0,
                    };
                    self.tail_len = 0;
                    for (bytes[byte_idx + 1 ..]) |rb| {
                        _ = self.state.stepByte(rb, self.mode, root_ptr, self.tools, false);
                    }
                    return;
                }
            }
            return;
        }

        // Unrelated special tokens never step into `json_body` / `match_tool_name`.
        if (f.is_special and self.state.phase != .literal_open and self.state.phase != .literal_close) {
            return;
        }

        for (bytes) |b| {
            if (!JsonState.isWs(b)) self.saw_payload_byte = true;
            if (!self.state.stepByte(b, self.mode, root_ptr, self.tools, false)) {
                break;
            }
        }
    }
};

fn isSafeSchemaKey(k: []const u8) bool {
    if (k.len == 0 or k.len > MAX_KEY_BYTES) return false;
    for (k) |b| {
        if (b < 0x20 or b == '"' or b == '\\') return false;
    }
    return true;
}

fn isSpecialControlTagBytes(slice: []const u8) bool {
    if (slice.len == 0) return false;
    return std.mem.eql(u8, slice, THINK_OPEN) or
        std.mem.eql(u8, slice, THINK_CLOSE) or
        std.mem.eql(u8, slice, GEMMA_THOUGHT_OPEN) or
        std.mem.eql(u8, slice, GEMMA_THOUGHT_CLOSE) or
        std.mem.eql(u8, slice, "<tool_call>") or
        std.mem.eql(u8, slice, "</tool_call>") or
        std.mem.startsWith(u8, slice, "<think") or
        std.mem.startsWith(u8, slice, "<|channel>");
}
