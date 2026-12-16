const std = @import("std");
const Io = std.Io;
const model = @import("../model/mod.zig");
const calibrate = @import("calibrate.zig");
const phase2_eval = @import("phase2_eval.zig");
const phase3_eval = @import("phase3_eval.zig");

pub const DomainKind = enum {
    fineweb_edu,
    dolma_prose,
    code,
    math,
    chat,
    multilingual,

    pub const ALL = [_]DomainKind{
        .fineweb_edu,
        .dolma_prose,
        .code,
        .math,
        .chat,
        .multilingual,
    };

    pub fn parse(s: []const u8) ?DomainKind {
        if (std.mem.eql(u8, s, "fineweb_edu")) return .fineweb_edu;
        if (std.mem.eql(u8, s, "dolma_prose")) return .dolma_prose;
        if (std.mem.eql(u8, s, "code")) return .code;
        if (std.mem.eql(u8, s, "math")) return .math;
        if (std.mem.eql(u8, s, "chat")) return .chat;
        if (std.mem.eql(u8, s, "multilingual")) return .multilingual;
        return null;
    }

    pub fn targetShare(self: DomainKind) f64 {
        return switch (self) {
            .fineweb_edu => 0.30,
            .dolma_prose => 0.25,
            .code => 0.20,
            .math => 0.10,
            .chat => 0.10,
            .multilingual => 0.05,
        };
    }

    pub fn idx(self: DomainKind) usize {
        return @intFromEnum(self);
    }
};

pub const PartitionKind = enum {
    calibration,
    development,
    confirmation,

    pub fn parse(s: []const u8) ?PartitionKind {
        if (std.mem.eql(u8, s, "calibration")) return .calibration;
        if (std.mem.eql(u8, s, "development")) return .development;
        if (std.mem.eql(u8, s, "confirmation")) return .confirmation;
        return null;
    }
};

pub const SPLIT_SEED: []const u8 = "refract-phase4-split-v1-20260401";
pub const CHAT_TEMPLATE_TAG: []const u8 = "qwen3_chatml_im_start_im_end_v1";

pub fn assignPartition(domain: DomainKind, canonical_group_id: []const u8) PartitionKind {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(SPLIT_SEED);
    hasher.update(":");
    hasher.update(@tagName(domain));
    hasher.update(":");
    hasher.update(canonical_group_id);
    var dig: [32]u8 = undefined;
    hasher.final(&dig);
    const val = std.mem.readInt(u64, dig[0..8], .little);
    const bucket = val % 100;
    if (bucket < 65) return .calibration;
    if (bucket < 83) return .development;
    return .confirmation;
}

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

pub fn normalizeTextHash(text: []const u8) [32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var prev_ws = true;
    for (text) |b| {
        if (b == ' ' or b == '\t' or b == '\n' or b == '\r') {
            if (!prev_ws) {
                hasher.update(" ");
                prev_ws = true;
            }
        } else {
            const lc = std.ascii.toLower(b);
            hasher.update(&.{lc});
            prev_ws = false;
        }
    }
    var dig: [32]u8 = undefined;
    hasher.final(&dig);
    return dig;
}

pub fn digestToHex(dig: [32]u8) [64]u8 {
    var hex: [64]u8 = undefined;
    const digits = "0123456789abcdef";
    for (dig, 0..) |b, i| {
        hex[i * 2] = digits[b >> 4];
        hex[i * 2 + 1] = digits[b & 0x0f];
    }
    return hex;
}

pub fn canonicalUrlHash(url: []const u8) ?[32]u8 {
    const trimmed = std.mem.trim(u8, url, " \t\r\n");
    if (trimmed.len < 8) return null;
    var s = trimmed;
    if (std.mem.startsWith(u8, s, "https://")) s = s[8..];
    if (std.mem.startsWith(u8, s, "http://")) s = s[7..];
    if (std.mem.startsWith(u8, s, "www.")) s = s[4..];
    if (std.mem.indexOfScalar(u8, s, '?')) |q| s = s[0..q];
    if (std.mem.indexOfScalar(u8, s, '#')) |h| s = s[0..h];
    while (s.len > 0 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
    if (s.len == 0) return null;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (s) |b| hasher.update(&.{std.ascii.toLower(b)});
    var dig: [32]u8 = undefined;
    hasher.final(&dig);
    return dig;
}

/// 64-hash 5-token shingle MinHash with 16-band x 4-row LSH for fast near-duplicate detection.
pub const MinHashIndex = struct {
    pub const NUM_HASHES: usize = 64;
    pub const NUM_BANDS: usize = 16;
    pub const ROWS_PER_BAND: usize = 4;

    allocator: std.mem.Allocator,
    band_tables: [NUM_BANDS]std.AutoHashMap(u64, u32),
    signatures: std.ArrayList([NUM_HASHES]u64),
    exact_hashes: std.AutoHashMap([32]u8, void),
    url_hashes: std.AutoHashMap([32]u8, void),

    pub fn init(allocator: std.mem.Allocator) MinHashIndex {
        var tables: [NUM_BANDS]std.AutoHashMap(u64, u32) = undefined;
        for (0..NUM_BANDS) |b| tables[b] = std.AutoHashMap(u64, u32).init(allocator);
        return .{
            .allocator = allocator,
            .band_tables = tables,
            .signatures = .empty,
            .exact_hashes = std.AutoHashMap([32]u8, void).init(allocator),
            .url_hashes = std.AutoHashMap([32]u8, void).init(allocator),
        };
    }

    pub fn deinit(self: *MinHashIndex) void {
        for (0..NUM_BANDS) |b| self.band_tables[b].deinit();
        self.signatures.deinit(self.allocator);
        self.exact_hashes.deinit();
        self.url_hashes.deinit();
    }

    pub fn computeSignature(tokens: []const u32) [NUM_HASHES]u64 {
        var sig: [NUM_HASHES]u64 = @splat(std.math.maxInt(u64));
        if (tokens.len < 5) {
            var h: u64 = 0x517cc1b727220a95;
            for (tokens) |t| h = splitMix64(h ^ @as(u64, t));
            for (0..NUM_HASHES) |k| sig[k] = splitMix64(h ^ (@as(u64, k) *% 0x9e3779b97f4a7c15));
            return sig;
        }
        // Stride for very long documents so signature computation stays O(1) while covering full document
        const max_shingles: usize = 2048;
        const n_shingles = tokens.len - 4;
        const stride: usize = @max(@as(usize, 1), n_shingles / max_shingles);
        var i: usize = 0;
        while (i < n_shingles) : (i += stride) {
            var sh: u64 = 0x243f6a8885a308d3;
            inline for (0..5) |j| {
                sh = splitMix64(sh ^ (@as(u64, tokens[i + j]) +% (@as(u64, j) *% 0x9e3779b97f4a7c15)));
            }
            for (0..NUM_HASHES) |k| {
                const hv = splitMix64(sh ^ (@as(u64, k + 1) *% 0xbf58476d1ce4e5b9));
                if (hv < sig[k]) sig[k] = hv;
            }
        }
        return sig;
    }

    fn bandKey(sig: *const [NUM_HASHES]u64, band: usize) u64 {
        var h: u64 = @as(u64, band) *% 0x94d049bb133111eb;
        const base = band * ROWS_PER_BAND;
        inline for (0..ROWS_PER_BAND) |r| {
            h = splitMix64(h ^ sig[base + r]);
        }
        return h;
    }

    pub fn jaccardEstimate(a: *const [NUM_HASHES]u64, b: *const [NUM_HASHES]u64) f64 {
        var eq: usize = 0;
        for (0..NUM_HASHES) |k| {
            if (a[k] == b[k]) eq += 1;
        }
        return @as(f64, @floatFromInt(eq)) / @as(f64, @floatFromInt(NUM_HASHES));
    }

    /// Returns true if duplicate or near-duplicate (exact hash, URL, or LSH Jaccard >= threshold).
    /// Otherwise inserts and returns false.
    pub fn checkAndInsert(
        self: *MinHashIndex,
        text_hash: [32]u8,
        url_hash: ?[32]u8,
        tokens: []const u32,
        jaccard_threshold: f64,
    ) !bool {
        if (self.exact_hashes.contains(text_hash)) return true;
        if (url_hash) |uh| {
            if (self.url_hashes.contains(uh)) return true;
        }
        const sig = computeSignature(tokens);
        for (0..NUM_BANDS) |b| {
            const bk = bandKey(&sig, b);
            if (self.band_tables[b].get(bk)) |other_idx| {
                const jac = jaccardEstimate(&sig, &self.signatures.items[other_idx]);
                if (jac >= jaccard_threshold) return true;
            }
        }
        const new_idx: u32 = @intCast(self.signatures.items.len);
        try self.signatures.append(self.allocator, sig);
        try self.exact_hashes.put(text_hash, {});
        if (url_hash) |uh| try self.url_hashes.put(uh, {});
        for (0..NUM_BANDS) |b| {
            const bk = bandKey(&sig, b);
            if (!self.band_tables[b].contains(bk)) {
                try self.band_tables[b].put(bk, new_idx);
            }
        }
        return false;
    }
};

fn containsSecretOrLeak(text: []const u8) bool {
    const blocked = [_][]const u8{
        "BEGIN RSA PRIVATE KEY",
        "BEGIN OPENSSH PRIVATE KEY",
        "BEGIN PRIVATE KEY",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_",
    };
    for (blocked) |pat| {
        if (std.mem.indexOf(u8, text, pat) != null) return true;
    }
    return false;
}

fn gunzipBytes(allocator: std.mem.Allocator, gz_bytes: []const u8) ![]u8 {
    var in_reader = std.Io.Reader.fixed(gz_bytes);
    var flate_buf: [std.compress.flate.max_window_len]u8 = undefined;
    var decomp = std.compress.flate.Decompress.init(&in_reader, .gzip, &flate_buf);
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    _ = try decomp.reader.streamRemaining(&out.writer);
    return out.toOwnedSlice();
}

/// Acquires bounded, stratified raw source shards for all 6 Phase IV domains:
/// - `fineweb-edu` (`sample-10BT`, fresh high offsets >= 200,000)
/// - `finemath` (`finemath-4plus`, stratified offsets)
/// - `fineweb-2` (5 languages: deu_Latn, fra_Latn, spa_Latn, cmn_Hani, dan_Latn)
/// - `the-stack-v2-dedup` actual code blobs from Software Heritage S3 HTTPS (cached locally, resumable)
pub fn acquirePhase4RawSources(
    allocator: std.mem.Allocator,
    io: Io,
    base_dir: []const u8,
) !void {
    const fw_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/fineweb_edu_fresh", .{base_dir});
    defer allocator.free(fw_dir);
    const fm_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/finemath_4plus", .{base_dir});
    defer allocator.free(fm_dir);
    const fw2_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/fineweb2", .{base_dir});
    defer allocator.free(fw2_dir);
    const blobs_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/stack_blobs", .{base_dir});
    defer allocator.free(blobs_dir);

    try Io.Dir.cwd().createDirPath(io, fw_dir);
    try Io.Dir.cwd().createDirPath(io, fm_dir);
    try Io.Dir.cwd().createDirPath(io, fw2_dir);
    try Io.Dir.cwd().createDirPath(io, blobs_dir);

    std.debug.print("\n=== [P4-G0] Acquiring fresh stratified Phase IV raw sources ===\n", .{});

    // 1. Fresh FineWeb-Edu (sample-10BT), strictly outside Phase III's 0..14900 offsets!
    const fw_start_pages = [_]usize{ 2000, 4500, 7000, 9500, 12000, 14500 };
    var fw_fetched: usize = 0;
    for (fw_start_pages) |sp| {
        fw_fetched += try calibrate.fetchHfDatasetPages(
            allocator,
            io,
            fw_dir,
            "HuggingFaceFW%2Ffineweb-edu",
            "sample-10BT",
            "train",
            "fw_fresh_",
            2,
            sp,
            null,
        );
    }
    std.debug.print("  [1/4] fineweb-edu fresh pages newly fetched: {d} (12 total pages across 6 strata)\n", .{fw_fetched});

    // 2. FineMath-4plus (stratified offsets)
    const fm_start_pages = [_]usize{ 500, 2500, 5000, 7500 };
    var fm_fetched: usize = 0;
    for (fm_start_pages) |sp| {
        fm_fetched += try calibrate.fetchHfDatasetPages(
            allocator,
            io,
            fm_dir,
            "HuggingFaceTB%2Ffinemath",
            "finemath-4plus",
            "train",
            "fm4p_",
            2,
            sp,
            null,
        );
    }
    std.debug.print("  [2/4] finemath-4plus pages newly fetched: {d} (8 total pages across 4 strata)\n", .{fm_fetched});

    // 3. FineWeb-2 multilingual (5 languages)
    const langs = [_][]const u8{ "deu_Latn", "fra_Latn", "spa_Latn", "cmn_Hani", "dan_Latn" };
    var fw2_fetched: usize = 0;
    for (langs) |lang| {
        const pfx = try std.fmt.allocPrint(allocator, "fw2_{s}_", .{lang});
        defer allocator.free(pfx);
        fw2_fetched += try calibrate.fetchHfDatasetPages(
            allocator,
            io,
            fw2_dir,
            "HuggingFaceFW%2Ffineweb-2",
            lang,
            "train",
            pfx,
            2,
            10,
            null,
        );
    }
    std.debug.print("  [3/4] fineweb-2 multilingual pages newly fetched: {d} (10 total pages across 5 languages)\n", .{fw2_fetched});

    // 4. The Stack v2 actual source code blobs from Software Heritage S3 public HTTPS
    const stack_meta_path = try std.fmt.allocPrint(allocator, "{s}/acquisition/candidates/stack_v2_candidates.jsonl", .{base_dir});
    defer allocator.free(stack_meta_path);
    const stack_meta_bytes = try Io.Dir.cwd().readFileAlloc(io, stack_meta_path, allocator, .unlimited);
    defer allocator.free(stack_meta_bytes);

    var bdir = try Io.Dir.cwd().openDir(io, blobs_dir, .{});
    defer bdir.close(io);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var swh_ok: usize = 0;
    var swh_cached: usize = 0;
    var swh_fail: usize = 0;
    var line_it = std.mem.splitScalar(u8, stack_meta_bytes, '\n');
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r\n");
        if (line.len == 0) continue;
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
        defer parsed.deinit();
        const bid_v = parsed.value.object.get("blob_id") orelse continue;
        const bid = switch (bid_v) {
            .string => |s| s,
            else => continue,
        };
        const out_name = try std.fmt.allocPrint(allocator, "{s}.txt", .{bid});
        defer allocator.free(out_name);
        if (bdir.openFile(io, out_name, .{})) |f| {
            f.close(io);
            swh_cached += 1;
            continue;
        } else |_| {}

        const url = try std.fmt.allocPrint(allocator, "https://softwareheritage.s3.amazonaws.com/content/{s}", .{bid});
        defer allocator.free(url);

        var body: std.Io.Writer.Allocating = .init(allocator);
        defer body.deinit();
        const res = client.fetch(.{
            .location = .{ .url = url },
            .response_writer = &body.writer,
        }) catch {
            swh_fail += 1;
            continue;
        };
        if (res.status != .ok or body.written().len < 16) {
            swh_fail += 1;
            continue;
        }
        const decompressed = gunzipBytes(allocator, body.written()) catch {
            swh_fail += 1;
            continue;
        };
        defer allocator.free(decompressed);
        if (!std.unicode.utf8ValidateSlice(decompressed) or containsSecretOrLeak(decompressed)) {
            swh_fail += 1;
            continue;
        }
        try bdir.writeFile(io, .{ .sub_path = out_name, .data = decompressed });
        swh_ok += 1;
    }
    std.debug.print("  [4/4] the-stack-v2-dedup SWH blobs: newly_fetched={d}, cached={d}, failed/filtered={d}\n", .{ swh_ok, swh_cached, swh_fail });
}

const IngestedDoc = struct {
    doc_id: []u8,
    group_id: []u8,
    source_label: []u8,
    domain: DomainKind,
    partition: PartitionKind,
    text_sha256: [64]u8,
    token_offset: usize,
    token_len: usize,

    fn deinit(self: *IngestedDoc, allocator: std.mem.Allocator) void {
        allocator.free(self.doc_id);
        allocator.free(self.group_id);
        allocator.free(self.source_label);
    }
};

fn buildOasstChatText(allocator: std.mem.Allocator, root_prompt: std.json.ObjectMap) !?[]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var cur_obj = root_prompt;
    var turns: usize = 0;
    while (turns < 12) {
        if (cur_obj.get("deleted")) |dv| {
            if (dv == .bool and dv.bool) break;
        }
        const text_v = cur_obj.get("text") orelse break;
        const role_v = cur_obj.get("role") orelse break;
        const text = switch (text_v) {
            .string => |s| std.mem.trim(u8, s, " \t\r\n"),
            else => break,
        };
        const role_raw = switch (role_v) {
            .string => |s| s,
            else => break,
        };
        if (text.len < 8) break;
        const chatml_role: []const u8 = if (std.mem.eql(u8, role_raw, "prompter")) "user" else "assistant";
        try out.print(allocator, "<|im_start|>{s}\n{s}<|im_end|>\n", .{ chatml_role, text });
        turns += 1;

        const replies_v = cur_obj.get("replies") orelse break;
        const replies = switch (replies_v) {
            .array => |a| a.items,
            else => break,
        };
        if (replies.len == 0) break;

        // Pick highest-quality (lowest rank, non-deleted) reply deterministically
        var best_idx: ?usize = null;
        var best_rank: i64 = std.math.maxInt(i64);
        for (replies, 0..) |rep, ri| {
            if (rep != .object) continue;
            if (rep.object.get("deleted")) |dv| {
                if (dv == .bool and dv.bool) continue;
            }
            const r_val: i64 = if (rep.object.get("rank")) |rv| switch (rv) {
                .integer => |iv| iv,
                else => 999,
            } else 999;
            if (best_idx == null or r_val < best_rank) {
                best_idx = ri;
                best_rank = r_val;
            }
        }
        const bi = best_idx orelse break;
        cur_obj = replies[bi].object;
    }
    if (turns < 2 or out.items.len < 200) {
        out.deinit(allocator);
        return null;
    }
    return try out.toOwnedSlice(allocator);
}

fn loadPhase3ExclusionIndex(
    allocator: std.mem.Allocator,
    io: Io,
    bpe: *const model.BpeTokenizer,
    p3_fw_dir: []const u8,
    p3_wt2_dir: []const u8,
    dedup: *MinHashIndex,
) !usize {
    var excluded: usize = 0;
    const dirs = [_][]const u8{ p3_fw_dir, p3_wt2_dir };
    for (dirs) |dpath| {
        var dir = Io.Dir.cwd().openDir(io, dpath, .{ .iterate = true }) catch continue;
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".json")) continue;
            const bytes = dir.readFileAlloc(io, entry.name, allocator, .unlimited) catch continue;
            defer allocator.free(bytes);
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch continue;
            defer parsed.deinit();
            const rows_v = parsed.value.object.get("rows") orelse continue;
            if (rows_v != .array) continue;
            for (rows_v.array.items) |item| {
                const row_obj = (item.object.get("row") orelse continue).object;
                const text = switch (row_obj.get("text") orelse continue) {
                    .string => |s| s,
                    else => continue,
                };
                if (text.len < 64) continue;
                const url_h: ?[32]u8 = if (row_obj.get("url")) |uv| switch (uv) {
                    .string => |s| canonicalUrlHash(s),
                    else => null,
                } else null;
                const th = normalizeTextHash(text);
                // Tokenize prefix for MinHash shingle exclusion (first 2048 chars fast & sufficient for LSH)
                const prefix_slice = text[0..@min(text.len, 2048)];
                const ids = bpe.encode(allocator, prefix_slice) catch continue;
                defer allocator.free(ids);
                _ = try dedup.checkAndInsert(th, url_h, ids, 0.65);
                excluded += 1;
            }
        }
    }
    return excluded;
}

const FrozenWindowEntry = struct {
    window_id: []u8,
    domain: DomainKind,
    is_packed: bool,
    doc_ids: []u8,
    token_offset: usize,
    token_len: usize,
    prompt_len: usize,
    cont_len: usize,
    prompt_sha256: [64]u8,
    target_sha256: [64]u8,
    window_sha256: [64]u8,

    fn deinit(self: *FrozenWindowEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.doc_ids);
    }
};

fn buildEvalWindowsForPartition(
    allocator: std.mem.Allocator,
    docs: []const IngestedDoc,
    all_tokens: *std.ArrayList(u32),
    partition: PartitionKind,
    prompt_len: usize,
    cont_len: usize,
    target_count: usize,
    per_domain_balanced: bool,
    sep_tokens: []const u32,
    tag_prefix: []const u8,
) ![]FrozenWindowEntry {
    const win_len = prompt_len + cont_len;
    var out: std.ArrayList(FrozenWindowEntry) = .empty;
    errdefer {
        for (out.items) |*e| e.deinit(allocator);
        out.deinit(allocator);
    }

    var used_doc = try allocator.alloc(bool, docs.len);
    defer allocator.free(used_doc);
    @memset(used_doc, false);

    if (per_domain_balanced) {
        const per_dom = @max(@as(usize, 1), target_count / DomainKind.ALL.len);
        for (DomainKind.ALL) |dom| {
            var added: usize = 0;
            // Pass 1: contiguous single documents >= win_len
            for (docs, 0..) |doc, di| {
                if (added >= per_dom) break;
                if (doc.partition != partition or doc.domain != dom or used_doc[di]) continue;
                if (doc.token_len < win_len) continue;
                used_doc[di] = true;
                const slice = all_tokens.items[doc.token_offset .. doc.token_offset + win_len];
                try out.append(allocator, .{
                    .window_id = try std.fmt.allocPrint(allocator, "{s}_{s}_w{d}", .{ tag_prefix, @tagName(dom), added }),
                    .domain = dom,
                    .is_packed = false,
                    .doc_ids = try allocator.dupe(u8, doc.doc_id),
                    .token_offset = doc.token_offset,
                    .token_len = win_len,
                    .prompt_len = prompt_len,
                    .cont_len = cont_len,
                    .prompt_sha256 = phase2_eval.hashTokenSliceHex(slice[0..prompt_len]),
                    .target_sha256 = phase2_eval.hashTokenSliceHex(slice[prompt_len .. prompt_len + cont_len]),
                    .window_sha256 = phase2_eval.hashTokenSliceHex(slice),
                });
                added += 1;
            }
            // Pass 2: explicitly packed multi-doc windows if domain has fewer single-doc >= win_len
            if (added < per_dom) {
                var pack: std.ArrayList(u32) = .empty;
                defer pack.deinit(allocator);
                var ids_buf: std.ArrayList(u8) = .empty;
                defer ids_buf.deinit(allocator);
                for (docs, 0..) |doc, di| {
                    if (added >= per_dom) break;
                    if (doc.partition != partition or doc.domain != dom or used_doc[di]) continue;
                    used_doc[di] = true;
                    if (pack.items.len > 0) {
                        try pack.appendSlice(allocator, sep_tokens);
                        try ids_buf.append(allocator, ',');
                    }
                    try pack.appendSlice(allocator, all_tokens.items[doc.token_offset .. doc.token_offset + doc.token_len]);
                    try ids_buf.appendSlice(allocator, doc.doc_id);
                    if (pack.items.len >= win_len) {
                        const off = all_tokens.items.len;
                        try all_tokens.appendSlice(allocator, pack.items[0..win_len]);
                        const slice = all_tokens.items[off .. off + win_len];
                        try out.append(allocator, .{
                            .window_id = try std.fmt.allocPrint(allocator, "{s}_{s}_pk_w{d}", .{ tag_prefix, @tagName(dom), added }),
                            .domain = dom,
                            .is_packed = true,
                            .doc_ids = try ids_buf.toOwnedSlice(allocator),
                            .token_offset = off,
                            .token_len = win_len,
                            .prompt_len = prompt_len,
                            .cont_len = cont_len,
                            .prompt_sha256 = phase2_eval.hashTokenSliceHex(slice[0..prompt_len]),
                            .target_sha256 = phase2_eval.hashTokenSliceHex(slice[prompt_len .. prompt_len + cont_len]),
                            .window_sha256 = phase2_eval.hashTokenSliceHex(slice),
                        });
                        added += 1;
                        pack.clearRetainingCapacity();
                        ids_buf = .empty;
                    }
                }
            }
        }
    } else {
        // Long-context windows: prefer contiguous long documents first, then explicitly tagged multi-doc packs
        var added: usize = 0;
        for (docs, 0..) |doc, di| {
            if (added >= target_count) break;
            if (doc.partition != partition or used_doc[di]) continue;
            if (doc.token_len < win_len) continue;
            used_doc[di] = true;
            const slice = all_tokens.items[doc.token_offset .. doc.token_offset + win_len];
            try out.append(allocator, .{
                .window_id = try std.fmt.allocPrint(allocator, "{s}_contig_w{d}", .{ tag_prefix, added }),
                .domain = doc.domain,
                .is_packed = false,
                .doc_ids = try allocator.dupe(u8, doc.doc_id),
                .token_offset = doc.token_offset,
                .token_len = win_len,
                .prompt_len = prompt_len,
                .cont_len = cont_len,
                .prompt_sha256 = phase2_eval.hashTokenSliceHex(slice[0..prompt_len]),
                .target_sha256 = phase2_eval.hashTokenSliceHex(slice[prompt_len .. prompt_len + cont_len]),
                .window_sha256 = phase2_eval.hashTokenSliceHex(slice),
            });
            added += 1;
        }
        if (added < target_count) {
            var pack: std.ArrayList(u32) = .empty;
            defer pack.deinit(allocator);
            var ids_buf: std.ArrayList(u8) = .empty;
            defer ids_buf.deinit(allocator);
            var dom_first: DomainKind = .fineweb_edu;
            for (docs, 0..) |doc, di| {
                if (added >= target_count) break;
                if (doc.partition != partition or used_doc[di]) continue;
                used_doc[di] = true;
                if (pack.items.len == 0) {
                    dom_first = doc.domain;
                } else {
                    try pack.appendSlice(allocator, sep_tokens);
                    try ids_buf.append(allocator, ',');
                }
                try pack.appendSlice(allocator, all_tokens.items[doc.token_offset .. doc.token_offset + doc.token_len]);
                try ids_buf.appendSlice(allocator, doc.doc_id);
                if (pack.items.len >= win_len) {
                    const off = all_tokens.items.len;
                    try all_tokens.appendSlice(allocator, pack.items[0..win_len]);
                    const slice = all_tokens.items[off .. off + win_len];
                    try out.append(allocator, .{
                        .window_id = try std.fmt.allocPrint(allocator, "{s}_pack_w{d}", .{ tag_prefix, added }),
                        .domain = dom_first,
                        .is_packed = true,
                        .doc_ids = try ids_buf.toOwnedSlice(allocator),
                        .token_offset = off,
                        .token_len = win_len,
                        .prompt_len = prompt_len,
                        .cont_len = cont_len,
                        .prompt_sha256 = phase2_eval.hashTokenSliceHex(slice[0..prompt_len]),
                        .target_sha256 = phase2_eval.hashTokenSliceHex(slice[prompt_len .. prompt_len + cont_len]),
                        .window_sha256 = phase2_eval.hashTokenSliceHex(slice),
                    });
                    added += 1;
                    pack.clearRetainingCapacity();
                    ids_buf = .empty;
                }
            }
        }
    }

    return out.toOwnedSlice(allocator);
}

fn writeEvalManifestFile(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    partition: PartitionKind,
    tok_sha: [64]u8,
    tokens_bin_rel: []const u8,
    tokens_bin_sha: [64]u8,
    w1k: []const FrozenWindowEntry,
    w4k: []const FrozenWindowEntry,
    w16k: []const FrozenWindowEntry,
    w32k: []const FrozenWindowEntry,
    w128k: []const FrozenWindowEntry,
) ![64]u8 {
    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(allocator);
    try js.print(allocator,
        \\{{
        \\  "schema_version": 2,
        \\  "partition": "{s}",
        \\  "split_seed": "{s}",
        \\  "chat_template": "{s}",
        \\  "tokenizer_sha256": "{s}",
        \\  "tokens_bin_path": "{s}",
        \\  "tokens_bin_sha256": "{s}",
        \\  "suites": {{
        \\
    , .{ @tagName(partition), SPLIT_SEED, CHAT_TEMPLATE_TAG, tok_sha, tokens_bin_rel, tokens_bin_sha });

    const SuitePair = struct { name: []const u8, list: []const FrozenWindowEntry };
    const suites = [_]SuitePair{
        .{ .name = "1k", .list = w1k },
        .{ .name = "4k", .list = w4k },
        .{ .name = "16k", .list = w16k },
        .{ .name = "32k", .list = w32k },
        .{ .name = "128k", .list = w128k },
    };
    for (suites, 0..) |sp, si| {
        try js.print(allocator, "    \"{s}\": [\n", .{sp.name});
        for (sp.list, 0..) |w, wi| {
            try js.print(allocator,
                \\      {{"window_id":"{s}","domain":"{s}","is_packed":{},"token_offset":{d},"token_len":{d},"prompt_len":{d},"cont_len":{d},"prompt_sha256":"{s}","target_sha256":"{s}","window_sha256":"{s}","doc_ids":"{s}"}}{s}
                \\
            , .{
                w.window_id,
                @tagName(w.domain),
                w.is_packed,
                w.token_offset,
                w.token_len,
                w.prompt_len,
                w.cont_len,
                w.prompt_sha256,
                w.target_sha256,
                w.window_sha256,
                w.doc_ids,
                if (wi + 1 < sp.list.len) "," else "",
            });
        }
        try js.print(allocator, "    ]{s}\n", .{if (si + 1 < suites.len) "," else ""});
    }
    try js.appendSlice(allocator, "  }\n}\n");

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = js.items });
    return phase3_eval.hashBytesHex(js.items);
}

const FitWindowEntry = struct {
    window_id: []u8,
    domain: DomainKind,
    doc_id: []u8,
    token_offset: usize,
    seq_len: usize,
    fit_row_start: usize,
    fit_row_count: usize,
    window_sha256: [64]u8,

    fn deinit(self: *FitWindowEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.doc_id);
    }
};

/// Builds nested calibration fitting windows across `DomainKind.ALL` according to `targetShare()`,
/// capping tokens per document so no giant document dominates, and preserving strict nestedness:
/// tier N=2048 is an exact prefix/subset of N=8192 ⊂ N=32768 ⊂ N=131072!
fn buildNestedFitPool(
    allocator: std.mem.Allocator,
    docs: []const IngestedDoc,
    all_tokens: []const u32,
    partition: PartitionKind,
    domain_filter: ?DomainKind,
    seq_len: usize,
    max_rows_total: usize,
    max_windows_per_doc: usize,
    tag: []const u8,
) ![]FitWindowEntry {
    // Collect per-domain candidate windows first (round-robin across documents within each domain)
    var dom_pools: [DomainKind.ALL.len]std.ArrayList(FitWindowEntry) = @splat(.empty);
    defer {
        for (&dom_pools) |*p| {
            for (p.items) |*e| e.deinit(allocator);
            p.deinit(allocator);
        }
    }

    for (DomainKind.ALL) |dom| {
        if (domain_filter) |df| {
            if (dom != df) continue;
        }
        const di = dom.idx();
        var pass_k: usize = 0;
        while (pass_k < max_windows_per_doc) : (pass_k += 1) {
            var added_this_pass: usize = 0;
            for (docs) |doc| {
                if (doc.partition != partition or doc.domain != dom) continue;
                const off = pass_k * seq_len;
                if (off + seq_len > doc.token_len) continue;
                const tok_off = doc.token_offset + off;
                const sl = all_tokens[tok_off .. tok_off + seq_len];
                try dom_pools[di].append(allocator, .{
                    .window_id = try std.fmt.allocPrint(allocator, "{s}_{s}_w{d}", .{ tag, @tagName(dom), dom_pools[di].items.len }),
                    .domain = dom,
                    .doc_id = try allocator.dupe(u8, doc.doc_id),
                    .token_offset = tok_off,
                    .seq_len = seq_len,
                    .fit_row_start = 0,
                    .fit_row_count = seq_len,
                    .window_sha256 = phase2_eval.hashTokenSliceHex(sl),
                });
                added_this_pass += 1;
            }
            if (added_this_pass == 0) break;
        }
    }

    // Interleave across domains in exact proportion to targetShare so ANY prefix of length M windows
    // maintains the target domain distribution and guarantees exact nestedness (2K ⊂ 8K ⊂ 32K ⊂ 131K)!
    const max_wins = max_rows_total / seq_len;
    var out: std.ArrayList(FitWindowEntry) = .empty;
    errdefer {
        for (out.items) |*e| e.deinit(allocator);
        out.deinit(allocator);
    }

    var cursors: [DomainKind.ALL.len]usize = @splat(0);
    while (out.items.len < max_wins) {
        var best_dom: ?usize = null;
        var best_deficit: f64 = -std.math.inf(f64);
        const total_so_far: f64 = @floatFromInt(out.items.len + 1);
        for (DomainKind.ALL) |dom| {
            const di = dom.idx();
            if (cursors[di] >= dom_pools[di].items.len) continue;
            const share = if (domain_filter != null) 1.0 else dom.targetShare();
            const want = share * total_so_far;
            const have: f64 = @floatFromInt(cursors[di]);
            const deficit = want - have;
            if (deficit > best_deficit) {
                best_deficit = deficit;
                best_dom = di;
            }
        }
        const bi = best_dom orelse break;
        // Move entry out of dom_pools[bi]
        const entry = dom_pools[bi].items[cursors[bi]];
        dom_pools[bi].items[cursors[bi]] = .{
            .window_id = try allocator.alloc(u8, 0),
            .domain = entry.domain,
            .doc_id = try allocator.alloc(u8, 0),
            .token_offset = 0,
            .seq_len = 0,
            .fit_row_start = 0,
            .fit_row_count = 0,
            .window_sha256 = @splat('0'),
        };
        cursors[bi] += 1;
        try out.append(allocator, entry);
    }
    return out.toOwnedSlice(allocator);
}

/// Builds a genuine long-history fitting tier: each window has causal length 4096 (from real contiguous
/// >=4096-token calibration documents), and fits on the trailing 512 rows `[3584..4096)` (real long-history GDN/attn state)!
fn buildLongHistoryFitPool(
    allocator: std.mem.Allocator,
    docs: []const IngestedDoc,
    all_tokens: []const u32,
    partition: PartitionKind,
    hist_seq_len: usize,
    fit_tail_rows: usize,
    max_fit_rows: usize,
) ![]FitWindowEntry {
    const max_wins = max_fit_rows / fit_tail_rows;
    var out: std.ArrayList(FitWindowEntry) = .empty;
    errdefer {
        for (out.items) |*e| e.deinit(allocator);
        out.deinit(allocator);
    }
    // Round-robin across domains for docs >= hist_seq_len
    var dom_docs: [DomainKind.ALL.len]std.ArrayList(usize) = @splat(.empty);
    defer for (&dom_docs) |*l| l.deinit(allocator);
    for (docs, 0..) |doc, di| {
        if (doc.partition != partition) continue;
        if (doc.token_len >= hist_seq_len) {
            try dom_docs[doc.domain.idx()].append(allocator, di);
        }
    }
    var cursors: [DomainKind.ALL.len]usize = @splat(0);
    var pass: usize = 0;
    while (out.items.len < max_wins and pass < 4) : (pass += 1) {
        var progressed = false;
        for (DomainKind.ALL) |dom| {
            const di = dom.idx();
            for (dom_docs[di].items) |doc_idx| {
                if (out.items.len >= max_wins) break;
                const doc = docs[doc_idx];
                const off = pass * hist_seq_len;
                if (off + hist_seq_len > doc.token_len) continue;
                const tok_off = doc.token_offset + off;
                const sl = all_tokens[tok_off .. tok_off + hist_seq_len];
                try out.append(allocator, .{
                    .window_id = try std.fmt.allocPrint(allocator, "lh4k_{s}_w{d}", .{ @tagName(dom), out.items.len }),
                    .domain = dom,
                    .doc_id = try allocator.dupe(u8, doc.doc_id),
                    .token_offset = tok_off,
                    .seq_len = hist_seq_len,
                    .fit_row_start = hist_seq_len - fit_tail_rows,
                    .fit_row_count = fit_tail_rows,
                    .window_sha256 = phase2_eval.hashTokenSliceHex(sl),
                });
                cursors[di] += 1;
                progressed = true;
            }
        }
        if (!progressed) break;
    }
    return out.toOwnedSlice(allocator);
}

pub const CorpusFreezeReport = struct {
    tokenizer_sha256: [64]u8,
    tokens_bin_sha256: [64]u8,
    fit_manifest_sha256: [64]u8,
    dev_manifest_sha256: [64]u8,
    confirm_manifest_sha256: [64]u8,
    p3_excluded_docs: usize,
    total_docs_accepted: usize,
    total_dups_rejected: usize,
    total_tokens: usize,
    domain_cal_tokens: [DomainKind.ALL.len]usize,
    domain_dev_tokens: [DomainKind.ALL.len]usize,
    domain_conf_tokens: [DomainKind.ALL.len]usize,
};

/// Native Zig Phase IV Corpus Builder:
/// Tokenizes all 6 domains with Qwen3.8 BPE, excludes all Phase III docs, runs global exact+URL+MinHash dedup,
/// assigns deterministic group-based partitions, writes `corpus_tokens.bin` + frozen manifests.
pub fn buildAndFreezePhase4Corpus(
    allocator: std.mem.Allocator,
    io: Io,
    hf_dir: []const u8,
    base_dir: []const u8,
    p3_fw_dir: []const u8,
    p3_wt2_dir: []const u8,
) !CorpusFreezeReport {
    const tok_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{hf_dir});
    defer allocator.free(tok_path);
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .unlimited);
    defer allocator.free(tok_bytes);
    const tok_sha = phase3_eval.hashBytesHex(tok_bytes);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();

    const sep_tokens = try bpe.encode(allocator, "\n\n");
    defer allocator.free(sep_tokens);

    std.debug.print("\n=== [P4-G0] Building & Freezing Multi-Domain Phase IV Corpus ===\n", .{});
    std.debug.print("  tokenizer_sha256: {s}\n", .{tok_sha[0..16]});

    var dedup = MinHashIndex.init(allocator);
    defer dedup.deinit();

    // 1. Exclude ALL Phase III fineweb-edu-qwen38 + wikitext2-full docs!
    const p3_excluded = try loadPhase3ExclusionIndex(allocator, io, &bpe, p3_fw_dir, p3_wt2_dir, &dedup);
    std.debug.print("  [1/7] Loaded Phase III exclusion index: {d} docs indexed\n", .{p3_excluded});

    var all_tokens: std.ArrayList(u32) = .empty;
    defer all_tokens.deinit(allocator);
    var docs: std.ArrayList(IngestedDoc) = .empty;
    defer {
        for (docs.items) |*d| d.deinit(allocator);
        docs.deinit(allocator);
    }

    var total_dups: usize = 0;
    var dom_cal_toks: [DomainKind.ALL.len]usize = @splat(0);
    var dom_dev_toks: [DomainKind.ALL.len]usize = @splat(0);
    var dom_conf_toks: [DomainKind.ALL.len]usize = @splat(0);

    const IngestCtx = struct {
        alloc: std.mem.Allocator,
        bpe: *const model.BpeTokenizer,
        dedup: *MinHashIndex,
        all_tokens: *std.ArrayList(u32),
        docs: *std.ArrayList(IngestedDoc),
        total_dups: *usize,
        dom_cal: *[DomainKind.ALL.len]usize,
        dom_dev: *[DomainKind.ALL.len]usize,
        dom_conf: *[DomainKind.ALL.len]usize,

        fn addDoc(
            self: *@This(),
            domain: DomainKind,
            doc_id: []const u8,
            group_id: []const u8,
            source_label: []const u8,
            url_opt: ?[]const u8,
            text: []const u8,
            max_chars: usize,
        ) !bool {
            if (text.len < 200 or containsSecretOrLeak(text)) return false;
            const clipped = if (text.len > max_chars) text[0..max_chars] else text;
            if (!std.unicode.utf8ValidateSlice(clipped)) return false;
            const th = normalizeTextHash(clipped);
            const uh = if (url_opt) |u| canonicalUrlHash(u) else null;

            const ids = self.bpe.encode(self.alloc, clipped) catch return false;
            defer self.alloc.free(ids);
            if (ids.len < 128) return false;

            const is_dup = try self.dedup.checkAndInsert(th, uh, ids, 0.65);
            if (is_dup) {
                self.total_dups.* += 1;
                return false;
            }

            const part = assignPartition(domain, group_id);
            const off = self.all_tokens.items.len;
            try self.all_tokens.appendSlice(self.alloc, ids);
            try self.docs.append(self.alloc, .{
                .doc_id = try self.alloc.dupe(u8, doc_id),
                .group_id = try self.alloc.dupe(u8, group_id),
                .source_label = try self.alloc.dupe(u8, source_label),
                .domain = domain,
                .partition = part,
                .text_sha256 = digestToHex(th),
                .token_offset = off,
                .token_len = ids.len,
            });
            switch (part) {
                .calibration => self.dom_cal[domain.idx()] += ids.len,
                .development => self.dom_dev[domain.idx()] += ids.len,
                .confirmation => self.dom_conf[domain.idx()] += ids.len,
            }
            return true;
        }
    };

    var ctx = IngestCtx{
        .alloc = allocator,
        .bpe = &bpe,
        .dedup = &dedup,
        .all_tokens = &all_tokens,
        .docs = &docs,
        .total_dups = &total_dups,
        .dom_cal = &dom_cal_toks,
        .dom_dev = &dom_dev_toks,
        .dom_conf = &dom_conf_toks,
    };

    // 2. Domain 1: fineweb_edu (fresh high offsets)
    {
        const fw_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/fineweb_edu_fresh", .{base_dir});
        defer allocator.free(fw_dir);
        var dir = try Io.Dir.cwd().openDir(io, fw_dir, .{ .iterate = true });
        defer dir.close(io);
        var fnames: std.ArrayList([]u8) = .empty;
        defer {
            for (fnames.items) |f| allocator.free(f);
            fnames.deinit(allocator);
        }
        var it = dir.iterate();
        while (try it.next(io)) |e| {
            if (e.kind == .file and std.mem.endsWith(u8, e.name, ".json")) {
                try fnames.append(allocator, try allocator.dupe(u8, e.name));
            }
        }
        std.mem.sort([]u8, fnames.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        var cnt: usize = 0;
        for (fnames.items) |fnm| {
            const bytes = try dir.readFileAlloc(io, fnm, allocator, .unlimited);
            defer allocator.free(bytes);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
            defer parsed.deinit();
            const rows_v = parsed.value.object.get("rows") orelse continue;
            for (rows_v.array.items, 0..) |item, ri| {
                const row = (item.object.get("row") orelse continue).object;
                const text = switch (row.get("text") orelse continue) {
                    .string => |s| s,
                    else => continue,
                };
                const url_opt: ?[]const u8 = if (row.get("url")) |uv| switch (uv) {
                    .string => |s| s,
                    else => null,
                } else null;
                const raw_id: []const u8 = if (row.get("id")) |iv| switch (iv) {
                    .string => |s| s,
                    else => fnm,
                } else fnm;
                const doc_id = try std.fmt.allocPrint(allocator, "fw:{s}:{d}", .{ fnm, ri });
                defer allocator.free(doc_id);
                const grp = url_opt orelse raw_id;
                if (try ctx.addDoc(.fineweb_edu, doc_id, grp, "fineweb-edu/sample-10BT", url_opt, text, 65536)) cnt += 1;
            }
        }
        std.debug.print("  [2/7] fineweb_edu accepted={d} docs (cal={d} dev={d} conf={d} toks)\n", .{ cnt, dom_cal_toks[0], dom_dev_toks[0], dom_conf_toks[0] });
    }

    // 3. Domain 2: dolma_prose (gutenberg + s2/peS2o + wikipedia + c4 + common-crawl, ZERO code)
    {
        const d_path = try std.fmt.allocPrint(allocator, "{s}/acquisition/candidates/dolma_prose_candidates.jsonl", .{base_dir});
        defer allocator.free(d_path);
        const bytes = try Io.Dir.cwd().readFileAlloc(io, d_path, allocator, .unlimited);
        defer allocator.free(bytes);
        var cnt: usize = 0;
        var lit = std.mem.splitScalar(u8, bytes, '\n');
        while (lit.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r\n");
            if (line.len == 0) continue;
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
            defer parsed.deinit();
            const obj = parsed.value.object;
            const src = switch (obj.get("source") orelse continue) {
                .string => |s| s,
                else => continue,
            };
            if (std.mem.eql(u8, src, "stack-dedup")) continue;
            const raw_id = switch (obj.get("id") orelse continue) {
                .string => |s| s,
                else => continue,
            };
            const text = switch (obj.get("text") orelse continue) {
                .string => |s| s,
                else => continue,
            };
            const doc_id = try std.fmt.allocPrint(allocator, "dolma:{s}:{s}", .{ src, raw_id });
            defer allocator.free(doc_id);
            const src_lbl = try std.fmt.allocPrint(allocator, "dolma-v1_6-sample/{s}", .{src});
            defer allocator.free(src_lbl);
            // Allow Gutenberg books up to 240K chars (~55K tokens) for genuine contiguous long-context windows!
            const cap_chars: usize = if (std.mem.eql(u8, src, "gutenberg")) 240_000 else 65_536;
            if (try ctx.addDoc(.dolma_prose, doc_id, raw_id, src_lbl, null, text, cap_chars)) cnt += 1;
        }
        std.debug.print("  [3/7] dolma_prose accepted={d} docs (cal={d} dev={d} conf={d} toks)\n", .{ cnt, dom_cal_toks[1], dom_dev_toks[1], dom_conf_toks[1] });
    }

    // 4. Domain 3: code (the-stack-v2-dedup actual source code blobs from SWH, grouped by repo_name!)
    {
        const s_path = try std.fmt.allocPrint(allocator, "{s}/acquisition/candidates/stack_v2_candidates.jsonl", .{base_dir});
        defer allocator.free(s_path);
        const blobs_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/stack_blobs", .{base_dir});
        defer allocator.free(blobs_dir);
        const bytes = try Io.Dir.cwd().readFileAlloc(io, s_path, allocator, .unlimited);
        defer allocator.free(bytes);
        var bdir = try Io.Dir.cwd().openDir(io, blobs_dir, .{});
        defer bdir.close(io);
        var cnt: usize = 0;
        var lit = std.mem.splitScalar(u8, bytes, '\n');
        while (lit.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r\n");
            if (line.len == 0) continue;
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
            defer parsed.deinit();
            const obj = parsed.value.object;
            const bid = switch (obj.get("blob_id") orelse continue) {
                .string => |s| s,
                else => continue,
            };
            const repo = switch (obj.get("repo_name") orelse continue) {
                .string => |s| s,
                else => continue,
            };
            const lang = switch (obj.get("language") orelse continue) {
                .string => |s| s,
                else => continue,
            };
            const bname = try std.fmt.allocPrint(allocator, "{s}.txt", .{bid});
            defer allocator.free(bname);
            const code_bytes = bdir.readFileAlloc(io, bname, allocator, .limited(256 * 1024)) catch continue;
            defer allocator.free(code_bytes);
            const doc_id = try std.fmt.allocPrint(allocator, "stackv2:{s}:{s}", .{ lang, bid[0..@min(bid.len, 16)] });
            defer allocator.free(doc_id);
            const src_lbl = try std.fmt.allocPrint(allocator, "the-stack-v2-dedup/{s}", .{lang});
            defer allocator.free(src_lbl);
            // Group strictly by repo_name so no repository crosses calibration/dev/confirm!
            if (try ctx.addDoc(.code, doc_id, repo, src_lbl, null, code_bytes, 48_000)) cnt += 1;
        }
        std.debug.print("  [4/7] code (stack-v2) accepted={d} files (cal={d} dev={d} conf={d} toks)\n", .{ cnt, dom_cal_toks[2], dom_dev_toks[2], dom_conf_toks[2] });
    }

    // 5. Domain 4: math (finemath-4plus)
    {
        const fm_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/finemath_4plus", .{base_dir});
        defer allocator.free(fm_dir);
        var dir = try Io.Dir.cwd().openDir(io, fm_dir, .{ .iterate = true });
        defer dir.close(io);
        var fnames: std.ArrayList([]u8) = .empty;
        defer {
            for (fnames.items) |f| allocator.free(f);
            fnames.deinit(allocator);
        }
        var it = dir.iterate();
        while (try it.next(io)) |e| {
            if (e.kind == .file and std.mem.endsWith(u8, e.name, ".json")) {
                try fnames.append(allocator, try allocator.dupe(u8, e.name));
            }
        }
        std.mem.sort([]u8, fnames.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        var cnt: usize = 0;
        for (fnames.items) |fnm| {
            const bytes = try dir.readFileAlloc(io, fnm, allocator, .unlimited);
            defer allocator.free(bytes);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
            defer parsed.deinit();
            const rows_v = parsed.value.object.get("rows") orelse continue;
            for (rows_v.array.items, 0..) |item, ri| {
                const row = (item.object.get("row") orelse continue).object;
                const text = switch (row.get("text") orelse continue) {
                    .string => |s| s,
                    else => continue,
                };
                const url_opt: ?[]const u8 = if (row.get("url")) |uv| switch (uv) {
                    .string => |s| s,
                    else => null,
                } else null;
                const doc_id = try std.fmt.allocPrint(allocator, "fm4p:{s}:{d}", .{ fnm, ri });
                defer allocator.free(doc_id);
                const grp = url_opt orelse doc_id;
                if (try ctx.addDoc(.math, doc_id, grp, "finemath/finemath-4plus", url_opt, text, 48_000)) cnt += 1;
            }
        }
        std.debug.print("  [5/7] math (finemath-4plus) accepted={d} docs (cal={d} dev={d} conf={d} toks)\n", .{ cnt, dom_cal_toks[3], dom_dev_toks[3], dom_conf_toks[3] });
    }

    // 6. Domain 5: chat (OpenAssistant/oasst1 reassembled conversation trees in Qwen3 ChatML!)
    {
        const oa_path = try std.fmt.allocPrint(allocator, "{s}/acquisition/oasst1/2023-04-12_oasst_ready.trees.jsonl", .{base_dir});
        defer allocator.free(oa_path);
        const bytes = try Io.Dir.cwd().readFileAlloc(io, oa_path, allocator, .unlimited);
        defer allocator.free(bytes);
        var cnt: usize = 0;
        var lit = std.mem.splitScalar(u8, bytes, '\n');
        while (lit.next()) |raw_line| {
            if (cnt >= 1600) break;
            const line = std.mem.trim(u8, raw_line, " \t\r\n");
            if (line.len == 0) continue;
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
            defer parsed.deinit();
            const obj = parsed.value.object;
            const tree_id = switch (obj.get("message_tree_id") orelse continue) {
                .string => |s| s,
                else => continue,
            };
            const prompt_v = obj.get("prompt") orelse continue;
            if (prompt_v != .object) continue;
            const chat_text = (try buildOasstChatText(allocator, prompt_v.object)) orelse continue;
            defer allocator.free(chat_text);
            const doc_id = try std.fmt.allocPrint(allocator, "oasst1:{s}", .{tree_id});
            defer allocator.free(doc_id);
            // Group strictly by message_tree_id!
            if (try ctx.addDoc(.chat, doc_id, tree_id, "OpenAssistant/oasst1", null, chat_text, 32_768)) cnt += 1;
        }
        std.debug.print("  [6/7] chat (oasst1 ChatML trees) accepted={d} trees (cal={d} dev={d} conf={d} toks)\n", .{ cnt, dom_cal_toks[4], dom_dev_toks[4], dom_conf_toks[4] });
    }

    // 7. Domain 6: multilingual (fineweb-2 across 5 languages)
    {
        const fw2_dir = try std.fmt.allocPrint(allocator, "{s}/acquisition/fineweb2", .{base_dir});
        defer allocator.free(fw2_dir);
        var dir = try Io.Dir.cwd().openDir(io, fw2_dir, .{ .iterate = true });
        defer dir.close(io);
        var fnames: std.ArrayList([]u8) = .empty;
        defer {
            for (fnames.items) |f| allocator.free(f);
            fnames.deinit(allocator);
        }
        var it = dir.iterate();
        while (try it.next(io)) |e| {
            if (e.kind == .file and std.mem.endsWith(u8, e.name, ".json")) {
                try fnames.append(allocator, try allocator.dupe(u8, e.name));
            }
        }
        std.mem.sort([]u8, fnames.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        var cnt: usize = 0;
        for (fnames.items) |fnm| {
            const bytes = try dir.readFileAlloc(io, fnm, allocator, .unlimited);
            defer allocator.free(bytes);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
            defer parsed.deinit();
            const rows_v = parsed.value.object.get("rows") orelse continue;
            for (rows_v.array.items, 0..) |item, ri| {
                const row = (item.object.get("row") orelse continue).object;
                const text = switch (row.get("text") orelse continue) {
                    .string => |s| s,
                    else => continue,
                };
                const url_opt: ?[]const u8 = if (row.get("url")) |uv| switch (uv) {
                    .string => |s| s,
                    else => null,
                } else null;
                const lang_s: []const u8 = if (row.get("language")) |lv| switch (lv) {
                    .string => |s| s,
                    else => "multi",
                } else "multi";
                const doc_id = try std.fmt.allocPrint(allocator, "fw2:{s}:{s}:{d}", .{ lang_s, fnm, ri });
                defer allocator.free(doc_id);
                const src_lbl = try std.fmt.allocPrint(allocator, "fineweb-2/{s}", .{lang_s});
                defer allocator.free(src_lbl);
                const grp = url_opt orelse doc_id;
                if (try ctx.addDoc(.multilingual, doc_id, grp, src_lbl, url_opt, text, 32_768)) cnt += 1;
            }
        }
        std.debug.print("  [7/7] multilingual (fineweb-2) accepted={d} docs (cal={d} dev={d} conf={d} toks)\n", .{ cnt, dom_cal_toks[5], dom_dev_toks[5], dom_conf_toks[5] });
    }

    // Build frozen evaluation suites BEFORE writing corpus_tokens.bin (packing appends to all_tokens)
    const dev_1k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .development, 64, 1024, 36, true, sep_tokens, "dev_1k");
    defer {
        for (dev_1k) |*w| w.deinit(allocator);
        allocator.free(dev_1k);
    }
    const dev_4k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .development, 3072, 1024, 12, true, sep_tokens, "dev_4k");
    defer {
        for (dev_4k) |*w| w.deinit(allocator);
        allocator.free(dev_4k);
    }
    const dev_16k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .development, 15360, 512, 8, false, sep_tokens, "dev_16k");
    defer {
        for (dev_16k) |*w| w.deinit(allocator);
        allocator.free(dev_16k);
    }
    const dev_32k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .development, 31744, 512, 8, false, sep_tokens, "dev_32k");
    defer {
        for (dev_32k) |*w| w.deinit(allocator);
        allocator.free(dev_32k);
    }
    const dev_128k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .development, 130816, 256, 2, false, sep_tokens, "dev_128k");
    defer {
        for (dev_128k) |*w| w.deinit(allocator);
        allocator.free(dev_128k);
    }

    const conf_1k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .confirmation, 64, 1024, 36, true, sep_tokens, "conf_1k");
    defer {
        for (conf_1k) |*w| w.deinit(allocator);
        allocator.free(conf_1k);
    }
    const conf_4k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .confirmation, 3072, 1024, 12, true, sep_tokens, "conf_4k");
    defer {
        for (conf_4k) |*w| w.deinit(allocator);
        allocator.free(conf_4k);
    }
    const conf_16k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .confirmation, 15360, 512, 8, false, sep_tokens, "conf_16k");
    defer {
        for (conf_16k) |*w| w.deinit(allocator);
        allocator.free(conf_16k);
    }
    const conf_32k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .confirmation, 31744, 512, 8, false, sep_tokens, "conf_32k");
    defer {
        for (conf_32k) |*w| w.deinit(allocator);
        allocator.free(conf_32k);
    }
    const conf_128k = try buildEvalWindowsForPartition(allocator, docs.items, &all_tokens, .confirmation, 130816, 256, 4, false, sep_tokens, "conf_128k");
    defer {
        for (conf_128k) |*w| w.deinit(allocator);
        allocator.free(conf_128k);
    }

    // Build nested fitting pools (strictly from calibration; val pool strictly from development!)
    const fit_div_131k = try buildNestedFitPool(allocator, docs.items, all_tokens.items, .calibration, null, 512, 131_072, 4, "cal_div");
    defer {
        for (fit_div_131k) |*w| w.deinit(allocator);
        allocator.free(fit_div_131k);
    }
    const fit_fw_32k = try buildNestedFitPool(allocator, docs.items, all_tokens.items, .calibration, .fineweb_edu, 512, 32_768, 4, "cal_fw");
    defer {
        for (fit_fw_32k) |*w| w.deinit(allocator);
        allocator.free(fit_fw_32k);
    }
    const fit_lh_32k = try buildLongHistoryFitPool(allocator, docs.items, all_tokens.items, .calibration, 4096, 512, 32_768);
    defer {
        for (fit_lh_32k) |*w| w.deinit(allocator);
        allocator.free(fit_lh_32k);
    }
    const cal_val_4k = try buildNestedFitPool(allocator, docs.items, all_tokens.items, .development, null, 512, 4_096, 2, "dev_val");
    defer {
        for (cal_val_4k) |*w| w.deinit(allocator);
        allocator.free(cal_val_4k);
    }

    // Write tokens/corpus_tokens.bin
    const tok_dir = try std.fmt.allocPrint(allocator, "{s}/tokens", .{base_dir});
    defer allocator.free(tok_dir);
    const man_dir = try std.fmt.allocPrint(allocator, "{s}/manifests", .{base_dir});
    defer allocator.free(man_dir);
    try Io.Dir.cwd().createDirPath(io, tok_dir);
    try Io.Dir.cwd().createDirPath(io, man_dir);

    const tokens_bin_path = try std.fmt.allocPrint(allocator, "{s}/tokens/corpus_tokens.bin", .{base_dir});
    defer allocator.free(tokens_bin_path);
    const raw_tok_bytes = std.mem.sliceAsBytes(all_tokens.items);
    const tokens_bin_sha = phase3_eval.hashBytesHex(raw_tok_bytes);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = tokens_bin_path, .data = raw_tok_bytes });

    // Write manifests/documents.jsonl
    {
        const docs_path = try std.fmt.allocPrint(allocator, "{s}/manifests/documents.jsonl", .{base_dir});
        defer allocator.free(docs_path);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        for (docs.items) |d| {
            try buf.print(allocator,
                "{{\"doc_id\":\"{s}\",\"domain\":\"{s}\",\"partition\":\"{s}\",\"source\":\"{s}\",\"token_offset\":{d},\"token_len\":{d},\"text_sha256\":\"{s}\"}}\n",
                .{ d.doc_id, @tagName(d.domain), @tagName(d.partition), d.source_label, d.token_offset, d.token_len, d.text_sha256 },
            );
        }
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = docs_path, .data = buf.items });
    }

    // Write manifests/fit_manifest.json
    const fit_path = try std.fmt.allocPrint(allocator, "{s}/manifests/fit_manifest.json", .{base_dir});
    defer allocator.free(fit_path);
    const fit_sha = blk_fit: {
        var js: std.ArrayList(u8) = .empty;
        defer js.deinit(allocator);
        try js.print(allocator,
            \\{{
            \\  "schema_version": 2,
            \\  "role": "calibration_and_dev_activation_validation_only",
            \\  "split_seed": "{s}",
            \\  "tokenizer_sha256": "{s}",
            \\  "tokens_bin_path": "{s}",
            \\  "tokens_bin_sha256": "{s}",
            \\  "tiers": {{
            \\
        , .{ SPLIT_SEED, tok_sha, tokens_bin_path, tokens_bin_sha });

        const TierSpec = struct { name: []const u8, slice: []const FitWindowEntry };
        const n2k = @min(fit_div_131k.len, 2048 / 512);
        const n8k = @min(fit_div_131k.len, 8192 / 512);
        const n32k = @min(fit_div_131k.len, 32768 / 512);
        const nfw2k = @min(fit_fw_32k.len, 2048 / 512);
        const tiers = [_]TierSpec{
            .{ .name = "diverse_2048", .slice = fit_div_131k[0..n2k] },
            .{ .name = "diverse_8192", .slice = fit_div_131k[0..n8k] },
            .{ .name = "diverse_32768", .slice = fit_div_131k[0..n32k] },
            .{ .name = "diverse_131072", .slice = fit_div_131k },
            .{ .name = "fw_only_2048", .slice = fit_fw_32k[0..nfw2k] },
            .{ .name = "fw_only_32768", .slice = fit_fw_32k },
            .{ .name = "diverse_32768_longhist", .slice = fit_lh_32k },
            .{ .name = "dev_act_val_4096", .slice = cal_val_4k },
        };
        for (tiers, 0..) |ts, ti| {
            try js.print(allocator, "    \"{s}\": [\n", .{ts.name});
            for (ts.slice, 0..) |w, wi| {
                try js.print(allocator,
                    "      {{\"window_id\":\"{s}\",\"domain\":\"{s}\",\"doc_id\":\"{s}\",\"token_offset\":{d},\"seq_len\":{d},\"fit_row_start\":{d},\"fit_row_count\":{d},\"window_sha256\":\"{s}\"}}{s}\n",
                    .{ w.window_id, @tagName(w.domain), w.doc_id, w.token_offset, w.seq_len, w.fit_row_start, w.fit_row_count, w.window_sha256, if (wi + 1 < ts.slice.len) "," else "" },
                );
            }
            try js.print(allocator, "    ]{s}\n", .{if (ti + 1 < tiers.len) "," else ""});
        }
        try js.appendSlice(allocator, "  }\n}\n");
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = fit_path, .data = js.items });
        break :blk_fit phase3_eval.hashBytesHex(js.items);
    };

    // Write manifests/dev_manifest.json and manifests/confirm_manifest.json
    const dev_path = try std.fmt.allocPrint(allocator, "{s}/manifests/dev_manifest.json", .{base_dir});
    defer allocator.free(dev_path);
    const dev_sha = try writeEvalManifestFile(allocator, io, dev_path, .development, tok_sha, tokens_bin_path, tokens_bin_sha, dev_1k, dev_4k, dev_16k, dev_32k, dev_128k);

    const conf_path = try std.fmt.allocPrint(allocator, "{s}/manifests/confirm_manifest.json", .{base_dir});
    defer allocator.free(conf_path);
    const conf_sha = try writeEvalManifestFile(allocator, io, conf_path, .confirmation, tok_sha, tokens_bin_path, tokens_bin_sha, conf_1k, conf_4k, conf_16k, conf_32k, conf_128k);

    // Write manifests/sources.json
    {
        const src_path = try std.fmt.allocPrint(allocator, "{s}/manifests/sources.json", .{base_dir});
        defer allocator.free(src_path);
        var sj: std.ArrayList(u8) = .empty;
        defer sj.deinit(allocator);
        try sj.print(allocator,
            \\{{
            \\  "schema_version": 2,
            \\  "split_seed": "{s}",
            \\  "chat_template": "{s}",
            \\  "tokenizer_sha256": "{s}",
            \\  "tokens_bin_sha256": "{s}",
            \\  "fit_manifest_sha256": "{s}",
            \\  "dev_manifest_sha256": "{s}",
            \\  "confirm_manifest_sha256": "{s}",
            \\  "phase3_excluded_docs": {d},
            \\  "total_docs_accepted": {d},
            \\  "total_dups_rejected": {d},
            \\  "total_tokens_stored": {d},
            \\  "sources": [
            \\
        , .{
            SPLIT_SEED,
            CHAT_TEMPLATE_TAG,
            tok_sha,
            tokens_bin_sha,
            fit_sha,
            dev_sha,
            conf_sha,
            p3_excluded,
            docs.items.len,
            total_dups,
            all_tokens.items.len,
        });
        try sj.print(allocator,
            \\    {{"domain":"fineweb_edu","repo":"HuggingFaceFW/fineweb-edu","config":"sample-10BT","revision":"87f09149ef4734204d70ed1d046ddc9ca3f2b8f9","license":"odc-by","target_share":0.30,"cal_tokens":{d},"dev_tokens":{d},"confirm_tokens":{d}}},
            \\    {{"domain":"dolma_prose","repo":"allenai/dolma","config":"v1_6-sample(gutenberg,s2,wiki,c4,cc)","revision":"7f48140530a023e9ea4c5cfb141160922727d4d3","license":"odc-by","target_share":0.25,"cal_tokens":{d},"dev_tokens":{d},"confirm_tokens":{d}}},
            \\    {{"domain":"code","repo":"bigcode/the-stack-v2-dedup","config":"permissive(C,C++,JS,Py,Rust,TS,Zig)+SWH-S3","revision":"611ef38fbfab78b65b38be47e870e4b3d70de038","license":"permissive_spdx","target_share":0.20,"cal_tokens":{d},"dev_tokens":{d},"confirm_tokens":{d}}},
            \\    {{"domain":"math","repo":"HuggingFaceTB/finemath","config":"finemath-4plus","revision":"e92b25a616738fe95dc186b64dfb19f9c8525594","license":"odc-by","target_share":0.10,"cal_tokens":{d},"dev_tokens":{d},"confirm_tokens":{d}}},
            \\    {{"domain":"chat","repo":"OpenAssistant/oasst1","config":"ready_trees_qwen3_chatml","revision":"fdf72ae0827c1cda404aff25b6603abec9e3399b","license":"apache-2.0","target_share":0.10,"cal_tokens":{d},"dev_tokens":{d},"confirm_tokens":{d}}},
            \\    {{"domain":"multilingual","repo":"HuggingFaceFW/fineweb-2","config":"deu_Latn,fra_Latn,spa_Latn,cmn_Hani,dan_Latn","revision":"af9c13333eb981300149d5ca60a8e9d659b276b9","license":"odc-by","target_share":0.05,"cal_tokens":{d},"dev_tokens":{d},"confirm_tokens":{d}}}
            \\  ],
            \\
        , .{
            dom_cal_toks[0], dom_dev_toks[0], dom_conf_toks[0],
            dom_cal_toks[1], dom_dev_toks[1], dom_conf_toks[1],
            dom_cal_toks[2], dom_dev_toks[2], dom_conf_toks[2],
            dom_cal_toks[3], dom_dev_toks[3], dom_conf_toks[3],
            dom_cal_toks[4], dom_dev_toks[4], dom_conf_toks[4],
            dom_cal_toks[5], dom_dev_toks[5], dom_conf_toks[5],
        });
        try sj.print(allocator,
            \\  "eval_counts": {{
            \\    "dev": {{"1k":{d},"4k":{d},"16k":{d},"32k":{d},"128k":{d}}},
            \\    "confirm": {{"1k":{d},"4k":{d},"16k":{d},"32k":{d},"128k":{d}}}
            \\  }},
            \\  "fit_tier_windows": {{
            \\    "diverse_131072": {d},
            \\    "fw_only_32768": {d},
            \\    "diverse_32768_longhist": {d},
            \\    "dev_act_val_4096": {d}
            \\  }}
            \\}}
            \\
        , .{
            dev_1k.len,
            dev_4k.len,
            dev_16k.len,
            dev_32k.len,
            dev_128k.len,
            conf_1k.len,
            conf_4k.len,
            conf_16k.len,
            conf_32k.len,
            conf_128k.len,
            fit_div_131k.len,
            fit_fw_32k.len,
            fit_lh_32k.len,
            cal_val_4k.len,
        });
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = src_path, .data = sj.items });
    }

    std.debug.print("  [P4-G0] FROZEN CORPUS COMPLETE:\n", .{});
    std.debug.print("    docs_accepted={d} | dups_rejected={d} | total_tokens={d}\n", .{ docs.items.len, total_dups, all_tokens.items.len });
    std.debug.print("    tokens_bin_sha={s} | fit_sha={s} | dev_sha={s} | confirm_sha={s}\n", .{
        tokens_bin_sha[0..16], fit_sha[0..16], dev_sha[0..16], conf_sha[0..16],
    });
    std.debug.print("    dev suites: 1k={d} 4k={d} 16k={d} 32k={d} 128k={d} | confirm suites: 1k={d} 4k={d} 16k={d} 32k={d} 128k={d}\n", .{
        dev_1k.len, dev_4k.len, dev_16k.len, dev_32k.len, dev_128k.len,
        conf_1k.len, conf_4k.len, conf_16k.len, conf_32k.len, conf_128k.len,
    });
    std.debug.print("    fit tiers: diverse_131k={d}w fw_only_32k={d}w longhist_4k={d}w dev_act_val={d}w\n", .{
        fit_div_131k.len, fit_fw_32k.len, fit_lh_32k.len, cal_val_4k.len,
    });

    return .{
        .tokenizer_sha256 = tok_sha,
        .tokens_bin_sha256 = tokens_bin_sha,
        .fit_manifest_sha256 = fit_sha,
        .dev_manifest_sha256 = dev_sha,
        .confirm_manifest_sha256 = conf_sha,
        .p3_excluded_docs = p3_excluded,
        .total_docs_accepted = docs.items.len,
        .total_dups_rejected = total_dups,
        .total_tokens = all_tokens.items.len,
        .domain_cal_tokens = dom_cal_toks,
        .domain_dev_tokens = dom_dev_toks,
        .domain_conf_tokens = dom_conf_toks,
    };
}

// ============================================================================
// Strict Fail-Closed Frozen Manifest Readers (Zero Re-Sampling / Zero Drift)
// ============================================================================

pub const LoadedEvalWindow = struct {
    window_id: []u8,
    domain: DomainKind,
    is_packed: bool,
    tokens: []u32,
    prompt_len: usize,
    cont_len: usize,
    prompt_sha256: [64]u8,
    target_sha256: [64]u8,
    window_sha256: [64]u8,

    pub fn deinit(self: *LoadedEvalWindow, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.tokens);
    }
};

pub const LoadedEvalSuite = struct {
    allocator: std.mem.Allocator,
    partition: PartitionKind,
    suite_name: []u8,
    manifest_sha256: [64]u8,
    tokenizer_sha256: [64]u8,
    windows: []LoadedEvalWindow,
    combined_target_sha256: [64]u8,

    pub fn deinit(self: *LoadedEvalSuite) void {
        for (self.windows) |*w| w.deinit(self.allocator);
        self.allocator.free(self.windows);
        self.allocator.free(self.suite_name);
    }

    /// Converts into `phase3_eval.DocumentWindowSet` view (duplicating slices) for seamless reuse.
    pub fn toDocumentWindowSet(self: *const LoadedEvalSuite, allocator: std.mem.Allocator) !phase3_eval.DocumentWindowSet {
        var out = try allocator.alloc(phase3_eval.DocumentWindow, self.windows.len);
        var init_n: usize = 0;
        errdefer {
            for (out[0..init_n]) |*w| w.deinit(allocator);
            allocator.free(out);
        }
        for (self.windows, 0..) |w, i| {
            out[i] = .{
                .doc_id = try allocator.dupe(u8, w.window_id),
                .source_file = try allocator.dupe(u8, @tagName(w.domain)),
                .tokens = try allocator.dupe(u32, w.tokens),
                .slice_sha256 = w.window_sha256,
            };
            init_n += 1;
        }
        return .{
            .allocator = allocator,
            .partition = if (self.partition == .confirmation) .fw_confirm else .fw_dev,
            .corpus_dir = try allocator.dupe(u8, self.suite_name),
            .windows = out,
            .combined_sha256 = self.combined_target_sha256,
            .files_scanned = 1,
        };
    }
};

pub const ConfirmationGuard = struct {
    allow_confirmation: bool = false,
    expected_manifest_sha256: ?[]const u8 = null,
    readonly_checkpoint_sha256: ?[]const u8 = null,
    expected_checkpoint_sha256: ?[]const u8 = null,
    readonly_checkpoint_manifest_sha256: ?[]const u8 = null,
    expected_checkpoint_manifest_sha256: ?[]const u8 = null,
};

pub fn loadFrozenEvalSuite(
    allocator: std.mem.Allocator,
    io: Io,
    manifest_path: []const u8,
    suite_name: []const u8,
    expected_tokenizer_sha256: *const [64]u8,
    guard: ConfirmationGuard,
) !LoadedEvalSuite {
    const m_bytes = try Io.Dir.cwd().readFileAlloc(io, manifest_path, allocator, .unlimited);
    defer allocator.free(m_bytes);
    const actual_m_sha = phase3_eval.hashBytesHex(m_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, m_bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const part_str = (root.get("partition") orelse return error.InvalidManifest).string;
    const partition = PartitionKind.parse(part_str) orelse return error.InvalidManifest;

    // Strict confirmation partition gate: requires explicit flag + expected manifest hash + checkpoint hash!
    if (partition == .confirmation) {
        if (!guard.allow_confirmation) return error.ConfirmationPartitionBlocked;
        const exp_m = guard.expected_manifest_sha256 orelse return error.ConfirmationManifestHashRequired;
        if (!std.mem.eql(u8, exp_m, &actual_m_sha)) return error.ConfirmationManifestHashMismatch;
        const ckpt_h = guard.readonly_checkpoint_sha256 orelse return error.ConfirmationCheckpointHashRequired;
        if (ckpt_h.len < 16) return error.ConfirmationCheckpointHashRequired;
        if (guard.expected_checkpoint_sha256) |exp_ckpt| {
            if (!std.mem.eql(u8, exp_ckpt, ckpt_h)) return error.ConfirmationCheckpointHashMismatch;
        }
        if (guard.expected_checkpoint_manifest_sha256) |exp_m_ckpt| {
            const act_m_ckpt = guard.readonly_checkpoint_manifest_sha256 orelse return error.ConfirmationCheckpointManifestHashRequired;
            if (!std.mem.eql(u8, exp_m_ckpt, act_m_ckpt)) return error.ConfirmationCheckpointManifestHashMismatch;
        }
    }

    const m_tok_sha = (root.get("tokenizer_sha256") orelse return error.InvalidManifest).string;
    if (!std.mem.eql(u8, m_tok_sha, expected_tokenizer_sha256)) return error.TokenizerHashMismatch;

    const bin_path = (root.get("tokens_bin_path") orelse return error.InvalidManifest).string;
    const exp_bin_sha = (root.get("tokens_bin_sha256") orelse return error.InvalidManifest).string;
    const bin_bytes = try Io.Dir.cwd().readFileAlloc(io, bin_path, allocator, .unlimited);
    defer allocator.free(bin_bytes);
    const actual_bin_sha = phase3_eval.hashBytesHex(bin_bytes);
    if (!std.mem.eql(u8, exp_bin_sha, &actual_bin_sha)) return error.TokenBufferHashMismatch;
    if (bin_bytes.len % @sizeOf(u32) != 0) return error.CorruptTokenBuffer;

    const n_tot_toks = bin_bytes.len / @sizeOf(u32);
    const suites_obj = (root.get("suites") orelse return error.InvalidManifest).object;
    const suite_arr = (suites_obj.get(suite_name) orelse return error.SuiteNotFound).array;
    if (suite_arr.items.len == 0) return error.EmptySuite;

    var windows = try allocator.alloc(LoadedEvalWindow, suite_arr.items.len);
    var init_n: usize = 0;
    errdefer {
        for (windows[0..init_n]) |*w| w.deinit(allocator);
        allocator.free(windows);
    }

    var comb_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (suite_arr.items, 0..) |item, wi| {
        const obj = item.object;
        const wid = (obj.get("window_id") orelse return error.InvalidManifest).string;
        const dom = DomainKind.parse((obj.get("domain") orelse return error.InvalidManifest).string) orelse return error.InvalidManifest;
        const is_packed = (obj.get("is_packed") orelse return error.InvalidManifest).bool;
        const tok_off: usize = @intCast((obj.get("token_offset") orelse return error.InvalidManifest).integer);
        const tok_len: usize = @intCast((obj.get("token_len") orelse return error.InvalidManifest).integer);
        const prompt_len: usize = @intCast((obj.get("prompt_len") orelse return error.InvalidManifest).integer);
        const cont_len: usize = @intCast((obj.get("cont_len") orelse return error.InvalidManifest).integer);
        if (tok_off + tok_len > n_tot_toks or prompt_len + cont_len != tok_len) return error.InvalidManifest;

        const toks = try allocator.alloc(u32, tok_len);
        errdefer allocator.free(toks);
        for (0..tok_len) |ti| {
            const bo = (tok_off + ti) * 4;
            toks[ti] = std.mem.readInt(u32, bin_bytes[bo..][0..4], .little);
        }

        const p_sha = phase2_eval.hashTokenSliceHex(toks[0..prompt_len]);
        const t_sha = phase2_eval.hashTokenSliceHex(toks[prompt_len .. prompt_len + cont_len]);
        const w_sha = phase2_eval.hashTokenSliceHex(toks);

        const exp_p = (obj.get("prompt_sha256") orelse return error.InvalidManifest).string;
        const exp_t = (obj.get("target_sha256") orelse return error.InvalidManifest).string;
        const exp_w = (obj.get("window_sha256") orelse return error.InvalidManifest).string;
        if (!std.mem.eql(u8, exp_p, &p_sha)) return error.PromptHashMismatch;
        if (!std.mem.eql(u8, exp_t, &t_sha)) return error.TargetHashMismatch;
        if (!std.mem.eql(u8, exp_w, &w_sha)) return error.WindowHashMismatch;

        comb_hasher.update(&t_sha);
        windows[wi] = .{
            .window_id = try allocator.dupe(u8, wid),
            .domain = dom,
            .is_packed = is_packed,
            .tokens = toks,
            .prompt_len = prompt_len,
            .cont_len = cont_len,
            .prompt_sha256 = p_sha,
            .target_sha256 = t_sha,
            .window_sha256 = w_sha,
        };
        init_n += 1;
    }

    var comb_dig: [32]u8 = undefined;
    comb_hasher.final(&comb_dig);
    return .{
        .allocator = allocator,
        .partition = partition,
        .suite_name = try allocator.dupe(u8, suite_name),
        .manifest_sha256 = actual_m_sha,
        .tokenizer_sha256 = expected_tokenizer_sha256.*,
        .windows = windows,
        .combined_target_sha256 = digestToHex(comb_dig),
    };
}

pub const LoadedFitWindow = struct {
    window_id: []u8,
    domain: DomainKind,
    tokens: []u32,
    fit_row_start: usize,
    fit_row_count: usize,
    window_sha256: [64]u8,

    pub fn deinit(self: *LoadedFitWindow, allocator: std.mem.Allocator) void {
        allocator.free(self.window_id);
        allocator.free(self.tokens);
    }
};

pub const LoadedFitTier = struct {
    allocator: std.mem.Allocator,
    tier_name: []u8,
    manifest_sha256: [64]u8,
    windows: []LoadedFitWindow,
    total_fit_rows: usize,
    total_forward_tokens: usize,
    domain_fit_rows: [DomainKind.ALL.len]usize,

    pub fn deinit(self: *LoadedFitTier) void {
        for (self.windows) |*w| w.deinit(self.allocator);
        self.allocator.free(self.windows);
        self.allocator.free(self.tier_name);
    }
};

pub fn loadFrozenFitTier(
    allocator: std.mem.Allocator,
    io: Io,
    fit_manifest_path: []const u8,
    tier_name: []const u8,
    expected_tokenizer_sha256: *const [64]u8,
) !LoadedFitTier {
    const m_bytes = try Io.Dir.cwd().readFileAlloc(io, fit_manifest_path, allocator, .unlimited);
    defer allocator.free(m_bytes);
    const actual_m_sha = phase3_eval.hashBytesHex(m_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, m_bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    // Unconditionally forbid confirmation manifests for fitting!
    if (root.get("partition")) |pv| {
        if (pv == .string and std.mem.eql(u8, pv.string, "confirmation")) {
            return error.ConfirmationPartitionBlocked;
        }
    }

    const m_tok_sha = (root.get("tokenizer_sha256") orelse return error.InvalidManifest).string;
    if (!std.mem.eql(u8, m_tok_sha, expected_tokenizer_sha256)) return error.TokenizerHashMismatch;

    const bin_path = (root.get("tokens_bin_path") orelse return error.InvalidManifest).string;
    const exp_bin_sha = (root.get("tokens_bin_sha256") orelse return error.InvalidManifest).string;
    const bin_bytes = try Io.Dir.cwd().readFileAlloc(io, bin_path, allocator, .unlimited);
    defer allocator.free(bin_bytes);
    const actual_bin_sha = phase3_eval.hashBytesHex(bin_bytes);
    if (!std.mem.eql(u8, exp_bin_sha, &actual_bin_sha)) return error.TokenBufferHashMismatch;

    const n_tot_toks = bin_bytes.len / @sizeOf(u32);
    const tiers_obj = (root.get("tiers") orelse return error.InvalidManifest).object;
    const arr = (tiers_obj.get(tier_name) orelse return error.TierNotFound).array;
    if (arr.items.len == 0) return error.EmptyTier;

    var windows = try allocator.alloc(LoadedFitWindow, arr.items.len);
    var init_n: usize = 0;
    errdefer {
        for (windows[0..init_n]) |*w| w.deinit(allocator);
        allocator.free(windows);
    }

    var tot_fit: usize = 0;
    var tot_fwd: usize = 0;
    var dom_rows: [DomainKind.ALL.len]usize = @splat(0);

    for (arr.items, 0..) |item, wi| {
        const obj = item.object;
        const wid = (obj.get("window_id") orelse return error.InvalidManifest).string;
        const dom = DomainKind.parse((obj.get("domain") orelse return error.InvalidManifest).string) orelse return error.InvalidManifest;
        const tok_off: usize = @intCast((obj.get("token_offset") orelse return error.InvalidManifest).integer);
        const seq_len: usize = @intCast((obj.get("seq_len") orelse return error.InvalidManifest).integer);
        const fit_start: usize = @intCast((obj.get("fit_row_start") orelse return error.InvalidManifest).integer);
        const fit_cnt: usize = @intCast((obj.get("fit_row_count") orelse return error.InvalidManifest).integer);
        if (tok_off + seq_len > n_tot_toks or fit_start + fit_cnt > seq_len) return error.InvalidManifest;

        const toks = try allocator.alloc(u32, seq_len);
        errdefer allocator.free(toks);
        for (0..seq_len) |ti| {
            const bo = (tok_off + ti) * 4;
            toks[ti] = std.mem.readInt(u32, bin_bytes[bo..][0..4], .little);
        }
        const w_sha = phase2_eval.hashTokenSliceHex(toks);
        const exp_w = (obj.get("window_sha256") orelse return error.InvalidManifest).string;
        if (!std.mem.eql(u8, exp_w, &w_sha)) return error.WindowHashMismatch;

        windows[wi] = .{
            .window_id = try allocator.dupe(u8, wid),
            .domain = dom,
            .tokens = toks,
            .fit_row_start = fit_start,
            .fit_row_count = fit_cnt,
            .window_sha256 = w_sha,
        };
        tot_fit += fit_cnt;
        tot_fwd += seq_len;
        dom_rows[dom.idx()] += fit_cnt;
        init_n += 1;
    }

    return .{
        .allocator = allocator,
        .tier_name = try allocator.dupe(u8, tier_name),
        .manifest_sha256 = actual_m_sha,
        .windows = windows,
        .total_fit_rows = tot_fit,
        .total_forward_tokens = tot_fwd,
        .domain_fit_rows = dom_rows,
    };
}
