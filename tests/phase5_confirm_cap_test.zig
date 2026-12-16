const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const model = refract.model;
const serve = refract.serve;
const p3e = refract.conversion.phase3_eval;
const p4c = refract.conversion.phase4_corpus;
const p5c = refract.conversion.phase5_corpus;
const p5l = refract.conversion.phase5_lock;
const p5s = refract.conversion.phase5_stats;
const p5cb = refract.conversion.phase5_confirm_builder;
const p5cap = refract.conversion.phase5_capability;

const LOCAL_QWEN38_DIRS = [_][]const u8{
    "zig-out/hf-cache/Qwen3.8-27B",
    "/Users/sebastian/Developer/refract/zig-out/hf-cache/Qwen3.8-27B",
};

fn findLocalQwen38Dir(io: std.Io) ?[]const u8 {
    for (LOCAL_QWEN38_DIRS) |dir| {
        var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch continue;
        d.close(io);
        return dir;
    }
    return null;
}

fn fillHex(comptime ch: u8) [64]u8 {
    return @splat(ch);
}

fn makeMinimalSyntheticBpe(allocator: std.mem.Allocator) !model.BpeTokenizer {
    const json =
        \\{
        \\  "version": "1.0",
        \\  "added_tokens": [
        \\    {"id": 100, "content": "<|endoftext|>", "special": true},
        \\    {"id": 101, "content": "<|im_start|>", "special": true},
        \\    {"id": 102, "content": "<|im_end|>", "special": true},
        \\    {"id": 103, "content": "<think>", "special": true},
        \\    {"id": 104, "content": "</think>", "special": true}
        \\  ],
        \\  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        \\  "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
        \\      "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15,
        \\      "q": 16, "r": 17, "s": 18, "t": 19, "u": 20, "v": 21, "w": 22, "x": 23,
        \\      "y": 24, "z": 25, "0": 26, "1": 27, "2": 28, "3": 29, "4": 30, "5": 31,
        \\      "6": 32, "7": 33, "8": 34, "9": 35, "Ġ": 36, "Ċ": 37, ".": 38, ",": 39,
        \\      ":": 40, "-": 41, "_": 42, "/": 43, "!": 44, "?": 45, "A": 46, "B": 47,
        \\      "C": 48, "D": 49, "E": 50, "F": 51, "G": 52, "H": 53, "I": 54, "J": 55,
        \\      "K": 56, "L": 57, "M": 58, "N": 59, "O": 60, "P": 61, "Q": 62, "R": 63,
        \\      "S": 64, "T": 65, "U": 66, "V": 67, "W": 68, "X": 69, "Y": 70, "Z": 71
        \\    },
        \\    "merges": []
        \\  }
        \\}
    ;
    return model.BpeTokenizer.initFromJsonBytes(allocator, json);
}

fn makeValidOpLock(seed: u64) p5l.OperatingPointLock {
    return .{
        .prefill_mode = "causal_group_frontier",
        .decode_mode = "rec_gen",
        .swa_window = 512,
        .block_size = 16,
        .recall_k = 16,
        .adaptive_policy = "fixed",
        .router_mode = "mean_key_q",
        .router_refresh_interval = 16,
        .router_inv_temp_milli = 4000,
        .router_min_layer_frac_milli = 350,
        .bg_mode = "hier_adaptive",
        .bg_adaptive_top_m = 32,
        .bg_log_w_bias_milli = 0,
        .recall_repr_mode = "compressed_kv_int8",
        .recall_halo_blocks = 1,
        .recall_kv_cache_cap_mib = 256,
        .native_kv_precision = "f32",
        .weight_quantization = "hint8_pc",
        .use_fused_hint8_decode = true,
        .recgen_cadence = 4,
        .seed = seed,
        .measurement_mode = "direct_monotonic",
        .load_drafter = false,
        .p5_group_q = 64,
        .p5_router_mode = "legacy",
        .p5_cache_policy = "stratified_coverage",
        .p5_miss_policy = "demote_to_bg_summary",
        .release_lower_enc_weights = true,
    };
}

test "AWSP-P5-G7-CONFIRM-CAP-1: 240 capability tasks deterministic generation, zero duplicates, zero Phase IV overlap" {
    const allocator = testing.allocator;

    var suite_a = try p5cap.buildCapabilityTaskSuite(allocator, p5cap.DEFAULT_CAPABILITY_SEED);
    defer suite_a.deinit();
    var suite_b = try p5cap.buildCapabilityTaskSuite(allocator, p5cap.DEFAULT_CAPABILITY_SEED);
    defer suite_b.deinit();
    var suite_c = try p5cap.buildCapabilityTaskSuite(allocator, p5cap.DEFAULT_CAPABILITY_SEED + 77);
    defer suite_c.deinit();

    // Exact >=200 target = 240 tasks (60 per category)
    try testing.expectEqual(@as(usize, 240), suite_a.tasks.len);
    try testing.expect(suite_a.tasks.len >= p5cap.MIN_CONFIRMATION_CAPABILITY_TASKS);
    try testing.expectEqualStrings(&suite_a.combined_prompt_sha256, &suite_b.combined_prompt_sha256);
    try testing.expect(!std.mem.eql(u8, &suite_a.combined_prompt_sha256, &suite_c.combined_prompt_sha256));

    var cat_counts: [p5cap.CapabilityCategory.ALL.len]usize = @splat(0);
    var seen_ids = std.StringHashMap(void).init(allocator);
    defer seen_ids.deinit();
    var seen_prompts = std.AutoHashMap([64]u8, void).init(allocator);
    defer seen_prompts.deinit();

    // Representative Phase IV 42-item screen substrings that must NEVER appear verbatim
    const p4_exposed_markers = [_][]const u8{
        "A bakery packs 14 boxes with 18 muffins",
        "Kyoto, Japan",
        "binarySearch(items: []const i32, target: i32)",
        "What is the capital of France?",
        "Which organelle generates most of a eukaryotic cell's ATP?",
    };

    for (suite_a.tasks, suite_b.tasks) |ta, tb| {
        try testing.expectEqualStrings(ta.task_id, tb.task_id);
        try testing.expectEqualStrings(ta.user_prompt, tb.user_prompt);
        try testing.expectEqualStrings(&ta.prompt_sha256, &tb.prompt_sha256);
        try testing.expect(ta.user_prompt.len >= 40);

        cat_counts[ta.category.idx()] += 1;

        try testing.expect(!seen_ids.contains(ta.task_id));
        try seen_ids.put(ta.task_id, {});

        try testing.expect(!seen_prompts.contains(ta.prompt_sha256));
        try seen_prompts.put(ta.prompt_sha256, {});

        for (p4_exposed_markers) |mk| {
            try testing.expect(std.mem.indexOf(u8, ta.user_prompt, mk) == null);
        }
    }

    for (cat_counts) |cnt| {
        try testing.expectEqual(@as(usize, 60), cnt);
    }
}

test "AWSP-P5-G7-CONFIRM-CAP-2: strict deterministic verifier positive & negative tests across all 4 categories" {
    const allocator = testing.allocator;

    var suite = try p5cap.buildCapabilityTaskSuite(allocator, p5cap.DEFAULT_CAPABILITY_SEED);
    defer suite.deinit();

    // --- 1. Math verifier (integer, rational fraction, tolerance, strict rejection) ---
    {
        const t_int = &suite.tasks[0]; // accounting integer
        const exp_n = t_int.verifier.math_numeric.num;
        const good_cot = try std.fmt.allocPrint(allocator, "Step 1: compute total cost.\nStep 2: subtract.\nANSWER: {d}<|im_end|>", .{exp_n});
        defer allocator.free(good_cot);
        const good_plain = try std.fmt.allocPrint(allocator, "{d}", .{exp_n});
        defer allocator.free(good_plain);
        const bad_off1 = try std.fmt.allocPrint(allocator, "ANSWER: {d}", .{exp_n + 1});
        defer allocator.free(bad_off1);
        const bad_sign = try std.fmt.allocPrint(allocator, "ANSWER: -{d}", .{exp_n});
        defer allocator.free(bad_sign);
        const bad_substr = try std.fmt.allocPrint(allocator, "ANSWER: {d}0", .{exp_n});
        defer allocator.free(bad_substr);
        const bad_ambig = try std.fmt.allocPrint(allocator, "ANSWER: {d} or 999", .{exp_n});
        defer allocator.free(bad_ambig);

        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_int, good_cot));
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_int, good_plain));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_int, bad_off1));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_int, bad_sign));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_int, bad_substr));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_int, bad_ambig));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_int, "ANSWER: 5/0"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_int, "no number here"));

        // Rational fraction task (index 10)
        const t_frac = &suite.tasks[10];
        const fn_num = t_frac.verifier.math_numeric.num;
        const fn_den = t_frac.verifier.math_numeric.den;
        const good_frac = try std.fmt.allocPrint(allocator, "ANSWER: {d}/{d}", .{ fn_num, fn_den });
        defer allocator.free(good_frac);
        const good_equiv = try std.fmt.allocPrint(allocator, "ANSWER: {d}/{d}", .{ fn_num * 3, fn_den * 3 });
        defer allocator.free(good_equiv);
        const good_dec = try std.fmt.allocPrint(allocator, "ANSWER: {d:.8}", .{@as(f64, @floatFromInt(fn_num)) / @as(f64, @floatFromInt(fn_den))});
        defer allocator.free(good_dec);
        const bad_tol = try std.fmt.allocPrint(allocator, "ANSWER: {d:.6}", .{(@as(f64, @floatFromInt(fn_num)) / @as(f64, @floatFromInt(fn_den))) + 0.01});
        defer allocator.free(bad_tol);

        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_frac, good_frac));
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_frac, good_equiv));
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_frac, good_dec));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_frac, bad_tol));
    }

    // --- 2. Instruction Following verifier (all 6 programmatic constraint families) ---
    {
        // 2a. json_exact (index 60: harbor=Bergen, berths=14, tidal=true)
        const t_json = &suite.tasks[60];
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_json, "{\"harbor\":\"Bergen\",\"berths\":14,\"tidal\":true}"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_json, "{\"harbor\":\"Bergen\",\"berths\":14,\"tidal\":true,\"extra\":1}"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_json, "{\"harbor\":\"Bergen\",\"berths\":\"14\",\"tidal\":true}"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_json, "```json\n{\"harbor\":\"Bergen\",\"berths\":14,\"tidal\":true}\n```"));

        // 2b. csv_exact (index 70: header=code,city,elevation, 3 data rows, 3 cols, row 1 col 0 = A1)
        const t_csv = &suite.tasks[70];
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_csv, "code,city,elevation\nA1,Zermatt,1608\nA2,Chamonix,1035\nA3,Davos,1560"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_csv, "code,city,elevation\nA1,Zermatt,1608\nA2,Chamonix,1035")); // wrong row count
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_csv, "code,city,elevation\nB1,Zermatt,1608\nA2,Chamonix,1035\nA3,Davos,1560")); // wrong required cell
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_csv, "code,city,elevation\nA1,Zermatt\nA2,Chamonix,1035\nA3,Davos,1560")); // wrong col count
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_csv, "```csv\ncode,city,elevation\nA1,Zermatt,1608\nA2,Chamonix,1035\nA3,Davos,1560\n```"));

        // 2c. numbered_list + forbidden word (index 80: 4 items, forbid "snow")
        const t_list = &suite.tasks[80];
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_list, "1. Wear insulated boots\n2. Carry thermal flask\n3. Pack extra mittens\n4. Check trail daylight"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_list, "1. Avoid deep snow\n2. Carry thermal flask\n3. Pack extra mittens\n4. Check trail daylight"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_list, "1. Boots\n2. Flask\n3. Mittens"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_list, "Here are tips:\n1. Boots\n2. Flask\n3. Mittens\n4. Map"));

        // 2d. delimited_case (index 90: [[ ... ]] uppercase containing GRANITE)
        const t_case = &suite.tasks[90];
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_case, "[[SOLID GRANITE RIDGE]]"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_case, "[[Solid GRANITE Ridge]]")); // lowercase violation
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_case, "SOLID GRANITE RIDGE")); // missing delimiters
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_case, "[[SOLID MARBLE RIDGE]]")); // missing required word

        // 2e. word_sentence_count (index 100: 8 words, 2 sentences, req "bridge", forbid "water")
        const t_ws = &suite.tasks[100];
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_ws, "The old bridge stands firm. Travelers cross daily."));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_ws, "The old bridge spans dark water. Travelers cross.")); // forbidden word
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_ws, "The old bridge stands firm and strong daily.")); // only 1 sentence
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_ws, "The bridge stands firm. Travelers cross daily.")); // 7 words != 8

        // 2f. kv_prefixed (index 110: RECORD_START / node=nordic-4 / port=8443 / mode=readonly / RECORD_END)
        const t_kv = &suite.tasks[110];
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_kv, "RECORD_START\nnode=nordic-4\nport=8443\nmode=readonly\nRECORD_END"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_kv, "RECORD_START\nnode=nordic-4\nport=8444\nmode=readonly\nRECORD_END"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_kv, "node=nordic-4\nport=8443\nmode=readonly"));
    }

    // --- 3. Code Reasoning verifier (exact normalized, zero substring false positives) ---
    {
        const t_bug = &suite.tasks[160]; // LINE 4
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_bug, "ANSWER: LINE 4"));
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_bug, "line 4"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_bug, "ANSWER: LINE 40"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_bug, "The bug is on LINE 4 because of <=."));

        const t_bigo = &suite.tasks[170]; // O(n^2)
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_bigo, "ANSWER: O(n^2)"));
        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_bigo, "`O(n^2)`"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_bigo, "ANSWER: O(n2)"));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_bigo, "ANSWER: O(n log n)"));
    }

    // --- 4. Grounded QA verifier (anti-substring strict normalized match) ---
    {
        const t_qa = &suite.tasks[180];
        const exp = t_qa.verifier.grounded_exact.expected;
        const good_qa = try std.fmt.allocPrint(allocator, "ANSWER: {s}<|im_end|>", .{exp});
        defer allocator.free(good_qa);
        const bad_substr = try std.fmt.allocPrint(allocator, "The answer is {s} or 99999", .{exp});
        defer allocator.free(bad_substr);
        const bad_suffix = try std.fmt.allocPrint(allocator, "ANSWER: {s}0", .{exp});
        defer allocator.free(bad_suffix);

        try testing.expect(try p5cap.verifyTaskResponse(allocator, t_qa, good_qa));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_qa, bad_substr));
        try testing.expect(!try p5cap.verifyTaskResponse(allocator, t_qa, bad_suffix));
    }
}

test "AWSP-P5-G7-CONFIRM-CAP-3: paired discordant CIs, §9.2-9.3 capability gate pass/fail & confirmation policy lock" {
    const allocator = testing.allocator;
    const io = testing.io;

    var suite = try p5cap.buildCapabilityTaskSuite(allocator, p5cap.DEFAULT_CAPABILITY_SEED);
    defer suite.deinit();

    // Build exact golden responses for all 240 tasks so we can simulate precise discordant patterns.
    var golden = try allocator.alloc([]u8, suite.tasks.len);
    var g_init: usize = 0;
    defer {
        for (golden[0..g_init]) |s| allocator.free(s);
        allocator.free(golden);
    }
    for (suite.tasks, 0..) |t, i| {
        golden[i] = switch (t.verifier) {
            .math_numeric => |m| if (m.den == 1)
                try std.fmt.allocPrint(allocator, "ANSWER: {d}", .{m.num})
            else
                try std.fmt.allocPrint(allocator, "ANSWER: {d}/{d}", .{ m.num, m.den }),
            .instruction => |ic| switch (ic) {
                .json_exact => |j| blk: {
                    var b: std.ArrayList(u8) = .empty;
                    errdefer b.deinit(allocator);
                    try b.append(allocator, '{');
                    for (j.fields, 0..) |f, fi| {
                        if (fi > 0) try b.append(allocator, ',');
                        try b.print(allocator, "\"{s}\":", .{f.key});
                        switch (f.val_type) {
                            .string => try b.print(allocator, "\"{s}\"", .{f.expected_str.?}),
                            .integer => try b.print(allocator, "{d}", .{f.expected_int.?}),
                            .boolean => try b.appendSlice(allocator, if (f.expected_bool.?) "true" else "false"),
                        }
                    }
                    try b.append(allocator, '}');
                    break :blk try b.toOwnedSlice(allocator);
                },
                .csv_exact => |c| blk: {
                    var b: std.ArrayList(u8) = .empty;
                    errdefer b.deinit(allocator);
                    try b.appendSlice(allocator, c.expected_header);
                    for (1..c.expected_rows) |r| {
                        try b.append(allocator, '\n');
                        for (0..c.expected_cols) |col| {
                            if (col > 0) try b.append(allocator, ',');
                            if (r == c.required_row_idx and col == c.required_col_idx) {
                                try b.appendSlice(allocator, c.required_cell);
                            } else {
                                try b.print(allocator, "val{d}_{d}", .{ r, col });
                            }
                        }
                    }
                    break :blk try b.toOwnedSlice(allocator);
                },
                .numbered_list => |n| blk: {
                    var b: std.ArrayList(u8) = .empty;
                    errdefer b.deinit(allocator);
                    for (0..n.exact_items) |k| {
                        if (k > 0) try b.append(allocator, '\n');
                        try b.print(allocator, "{d}. item_{d}", .{ k + 1, k + 1 });
                    }
                    break :blk try b.toOwnedSlice(allocator);
                },
                .delimited_case => |d| blk: {
                    const wbuf = try allocator.dupe(u8, d.required_word);
                    defer allocator.free(wbuf);
                    for (wbuf) |*ch| ch.* = if (d.require_uppercase) std.ascii.toUpper(ch.*) else std.ascii.toLower(ch.*);
                    const filler = if (d.require_uppercase) "ALPHA BETA" else "alpha beta";
                    break :blk try std.fmt.allocPrint(allocator, "{s}{s} {s}{s}", .{ d.prefix, filler, wbuf, d.suffix });
                },
                .word_sentence_count => |w| blk: {
                    var b: std.ArrayList(u8) = .empty;
                    errdefer b.deinit(allocator);
                    // Emit exact_words words split into exact_sentences sentences containing required_word
                    for (0..w.exact_words) |wi| {
                        if (wi > 0) try b.append(allocator, ' ');
                        if (wi == 0) {
                            try b.appendSlice(allocator, w.required_word);
                        } else {
                            try b.print(allocator, "word{d}", .{wi});
                        }
                        if (wi + 1 == w.exact_words) {
                            try b.append(allocator, '.');
                        } else if (w.exact_sentences > 1 and wi < w.exact_sentences - 1) {
                            try b.append(allocator, '.');
                        }
                    }
                    break :blk try b.toOwnedSlice(allocator);
                },
                .kv_prefixed => |k| blk: {
                    var b: std.ArrayList(u8) = .empty;
                    errdefer b.deinit(allocator);
                    try b.appendSlice(allocator, k.prefix_line);
                    for (k.pairs) |p| {
                        try b.print(allocator, "\n{s}={s}", .{ p.key, p.val });
                    }
                    try b.print(allocator, "\n{s}", .{k.suffix_line});
                    break :blk try b.toOwnedSlice(allocator);
                },
            },
            .code_exact => |c| try std.fmt.allocPrint(allocator, "ANSWER: {s}", .{c.expected}),
            .grounded_exact => |g| try std.fmt.allocPrint(allocator, "ANSWER: {s}", .{g.expected}),
        };
        g_init += 1;
        // Every single one of the 240 golden answers MUST verify true!
        try testing.expect(try p5cap.verifyTaskResponse(allocator, &t, golden[i]));
    }

    const nat_out = try allocator.alloc(p5cap.ModelTaskOutcome, suite.tasks.len);
    defer allocator.free(nat_out);
    const cand_out = try allocator.alloc(p5cap.ModelTaskOutcome, suite.tasks.len);
    defer allocator.free(cand_out);

    // Case A (PASS): 234 both_pass, 2 cand_only, 3 nat_only, 1 both_fail -> C-N = -0.42pp, CI lo >= -5.0pp, all cats >= -10pp
    for (suite.tasks, 0..) |t, i| {
        const nat_ok = (i != 5 and i != 65 and i != 185);
        const cand_ok = (i != 10 and i != 70 and i != 130 and i != 185);
        nat_out[i] = .{ .task_id = t.task_id, .prompt_sha256 = t.prompt_sha256, .response_text = if (nat_ok) golden[i] else "WRONG" };
        cand_out[i] = .{ .task_id = t.task_id, .prompt_sha256 = t.prompt_sha256, .response_text = if (cand_ok) golden[i] else "WRONG" };
    }
    const rep_pass = try p5cap.evaluateCapabilityOutcomes(allocator, suite.tasks, cand_out, nat_out, .{}, .{ .replicates = 2000, .seed = 99 });
    try testing.expect(rep_pass.gate.overall_passed);
    try testing.expect(rep_pass.aggregate_ci_passed);
    try testing.expect(rep_pass.all_categories_passed);
    try testing.expectEqual(@as(usize, 234), rep_pass.paired_aggregate.?.n_both_pass);
    try testing.expectEqual(@as(usize, 2), rep_pass.paired_aggregate.?.n_cand_only);
    try testing.expectEqual(@as(usize, 3), rep_pass.paired_aggregate.?.n_native_only);
    try testing.expectEqual(@as(usize, 1), rep_pass.paired_aggregate.?.n_both_fail);

    // Case B (FAIL single category > -10pp regression while aggregate stays small): fail 7/60 math tasks (-11.67pp in math!)
    for (suite.tasks, 0..) |t, i| {
        nat_out[i] = .{ .task_id = t.task_id, .prompt_sha256 = t.prompt_sha256, .response_text = golden[i] };
        cand_out[i] = .{ .task_id = t.task_id, .prompt_sha256 = t.prompt_sha256, .response_text = if (i < 7) "WRONG" else golden[i] };
    }
    const rep_cat_fail = try p5cap.evaluateCapabilityOutcomes(allocator, suite.tasks, cand_out, nat_out, .{}, .{ .replicates = 2000, .seed = 99 });
    try testing.expect(!rep_cat_fail.gate.overall_passed);
    try testing.expect(!rep_cat_fail.all_categories_passed);
    try testing.expect(!rep_cat_fail.per_category[p5cap.CapabilityCategory.math.idx()].category_gate_passed);

    // Case C (FAIL non-zero lower encoder decode dispatches in RecGen)
    cand_out[0].lower_enc_decode_dispatches = 1;
    try testing.expectError(
        error.LowerEncoderDispatchedInRecGen,
        p5cap.evaluateCapabilityOutcomes(allocator, suite.tasks, cand_out, nat_out, .{}, .{ .replicates = 500, .seed = 99 }),
    );
    cand_out[0].lower_enc_decode_dispatches = 0;

    // Case D (Policy & ledger safety checks)
    try testing.expectError(error.Phase4LedgerProtected, p5cap.validatePhase5LedgerPath("docs/experiments/wsp/phase4_ledger.jsonl"));
    try testing.expectError(error.DrafterMustBeDisabled, p5cap.validateG7CapabilityPolicy(allocator, io, .{ .load_drafter = true }, null));
    try testing.expectError(error.ConfirmationSubsetForbidden, p5cap.validateG7CapabilityPolicy(allocator, io, .{
        .partition = .confirmation,
        .eval_limit = 50,
    }, null));
    try testing.expectError(error.ConfirmationRequiresPromotionLock, p5cap.validateG7CapabilityPolicy(allocator, io, .{
        .partition = .confirmation,
        .promotion_lock_path = null,
    }, null));
    try testing.expectError(error.OracleModeForbiddenOnConfirmation, p5cap.validateG7CapabilityPolicy(allocator, io, .{
        .partition = .confirmation,
        .recall_repr_mode = .exact_kv_oracle,
    }, null));

    // Format ledger record and verify valid single-line JSON + atomic append
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const ledger_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/p5_g7_cap_ledger.jsonl", .{tmp.sub_path});
    defer allocator.free(ledger_path);
    const rec_line = try p5cap.formatCapabilityLedgerRecord(
        allocator,
        "p5_g7_cap_test_run_1",
        "2026-12-16T12:00:00Z",
        "photon_cand",
        .development,
        p5cap.DEFAULT_CAPABILITY_SEED,
        null,
        &rep_pass,
    );
    defer allocator.free(rec_line);
    try p5l.appendLedgerLineAtomic(allocator, io, ledger_path, rec_line, true);
    try testing.expect(try p5l.ledgerContainsRunId(allocator, io, ledger_path, "p5_g7_cap_test_run_1"));
}

test "AWSP-P5-G7-CONFIRM-CAP-4: Schema v3 confirm corpus builder, dedupe, contiguous-vs-packed honesty, role_masks & promotion lock round-trip" {
    const allocator = testing.allocator;
    const io = testing.io;

    // Load real Qwen3.8 tokenizer + chat_template.jinja when present on disk; otherwise fall back cleanly to synthetic BPE.
    var bpe: model.BpeTokenizer = undefined;
    var tmpl_opt: ?serve.template.ChatTemplate = null;
    defer if (tmpl_opt) |*t| t.deinit();
    var assets: p5c.ChatAssetHashes = .{
        .tokenizer_sha256 = p5c.QWEN38_TOKENIZER_SHA256,
        .tokenizer_config_sha256 = p5c.QWEN38_TOKENIZER_CONFIG_SHA256,
        .chat_template_sha256 = p5c.QWEN38_CHAT_TEMPLATE_SHA256,
    };

    if (findLocalQwen38Dir(io)) |qdir| {
        assets = try p5c.hashQwen38TokenizerAssets(allocator, io, qdir);
        const tok_p = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{qdir});
        defer allocator.free(tok_p);
        const tb = try std.Io.Dir.cwd().readFileAlloc(io, tok_p, allocator, .unlimited);
        defer allocator.free(tb);
        bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tb);

        const tmpl_p = try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{qdir});
        defer allocator.free(tmpl_p);
        tmpl_opt = try serve.template.ChatTemplate.loadFromFile(allocator, std.Io.Dir.cwd(), io, tmpl_p);
    } else {
        bpe = try makeMinimalSyntheticBpe(allocator);
    }
    defer bpe.deinit();

    // Seed P1-P4 prior exclusion index with a doc_id, group_key, normalized text hash, AND 13-token shingle prior doc
    var prior = p5cb.PriorExclusionIndex.init(allocator);
    defer prior.deinit();

    const prior_norm_text = "Archive beacon telemetry from northern fjord weather stations recorded steady pressure across winter storm fronts with calibrated barometers and tide sensors.";
    try prior.addPriorEntry(
        "fw:prior_doc_001",
        "prior_group_001",
        p4c.normalizeTextHash(prior_norm_text),
        null,
        .fineweb_edu,
    );
    const prior_shingle_text = "Unique geological stratigraphy survey across basalt plateaus demonstrates clear columnar jointing patterns formed during rapid Miocene lava cooling episodes across twelve basins.";
    const prior_shingle_toks = try bpe.encodeNoSpecial(allocator, prior_shingle_text);
    defer allocator.free(prior_shingle_toks);
    try prior.addPriorTokens(prior_shingle_toks);

    // Prepare candidate documents spanning all 6 domains, plus deliberate P1-P4 & duplicate traps!
    var cands: std.ArrayList(p5cb.CandidateDocRecord) = .empty;
    defer {
        for (cands.items) |*c| c.deinit(allocator);
        cands.deinit(allocator);
    }

    // Trap 1: Prior doc_id duplicate -> MUST be rejected
    try cands.append(allocator, .{
        .doc_id = try allocator.dupe(u8, "fw:prior_doc_001"),
        .group_kind = .document_id,
        .raw_group_key = try allocator.dupe(u8, "fresh_grp_trap1"),
        .source_label = try allocator.dupe(u8, "fineweb-edu"),
        .source_revision = try allocator.dupe(u8, "rev1"),
        .license = try allocator.dupe(u8, "odc-by"),
        .domain = .fineweb_edu,
        .raw_text = try allocator.dupe(u8, "Fresh unique text body that is plenty long enough to pass character length filters easily when testing prior doc id rejection."),
    });

    // Trap 2: Prior normalized hash duplicate (altered case + extra whitespace!) -> MUST be rejected
    try cands.append(allocator, .{
        .doc_id = try allocator.dupe(u8, "fw:fresh_id_trap2"),
        .group_kind = .document_id,
        .raw_group_key = try allocator.dupe(u8, "fresh_grp_trap2"),
        .source_label = try allocator.dupe(u8, "fineweb-edu"),
        .source_revision = try allocator.dupe(u8, "rev1"),
        .license = try allocator.dupe(u8, "odc-by"),
        .domain = .fineweb_edu,
        .raw_text = try allocator.dupe(u8, "  ARCHIVE   BEACON TELEMETRY from northern fjord weather stations recorded steady pressure across winter storm fronts with calibrated barometers and tide sensors.  "),
    });

    // Trap 3a: High-overlap near-duplicate of P1-P4 prior doc -> MUST be rejected by MinHash LSH
    try cands.append(allocator, .{
        .doc_id = try allocator.dupe(u8, "fw:fresh_id_trap3a"),
        .group_kind = .document_id,
        .raw_group_key = try allocator.dupe(u8, "fresh_grp_trap3a"),
        .source_label = try allocator.dupe(u8, "fineweb-edu"),
        .source_revision = try allocator.dupe(u8, "rev1"),
        .license = try allocator.dupe(u8, "odc-by"),
        .domain = .fineweb_edu,
        .raw_text = try std.fmt.allocPrint(allocator, "Note: {s}", .{prior_shingle_text}),
    });

    // Trap 3b: Partial copy-paste (low global Jaccard < 0.70, but >= 25% 13-token shingle containment) -> MUST be rejected by 13-token shingle LSH!
    try cands.append(allocator, .{
        .doc_id = try allocator.dupe(u8, "fw:fresh_id_trap3b"),
        .group_kind = .document_id,
        .raw_group_key = try allocator.dupe(u8, "fresh_grp_trap3b"),
        .source_label = try allocator.dupe(u8, "fineweb-edu"),
        .source_revision = try allocator.dupe(u8, "rev1"),
        .license = try allocator.dupe(u8, "odc-by"),
        .domain = .fineweb_edu,
        .raw_text = try std.fmt.allocPrint(
            allocator,
            "Distinct coastal meteorological report from Bergen and Tromso monitoring tidal channels, harbor breakwaters, and winter barometer drift. {s} Additional independent forestry notes regarding timber canopy density across alpine granite valleys.",
            .{prior_shingle_text},
        ),
    });

    // Generate deterministic confirmation-partition documents across all 6 domains
    // Find canonical group keys that hash to `.confirmation` under `DEFAULT_CONFIRM_SPLIT_SEED`!
    const vocab_words = [_][]const u8{
        "alder",   "birch",   "cedar",   "dune",   "estuary", "fjord",  "granite", "harbor",
        "isotope", "juniper", "kelp",    "larch",  "meadow",  "nickel", "ochre",   "pewter",
        "quartz",  "rivet",   "slate",   "timber", "umber",   "valve",  "willow",  "zircon",
        "anchor",  "beacon",  "compass", "delta",  "ember",   "flint",  "garnet",  "heath",
    };

    var global_seed: usize = 0;
    for (p4c.DomainKind.ALL) |dom| {
        const gkind: p5c.GroupKeyKind = switch (dom) {
            .code => .repo_name,
            .chat => .conversation_tree_id,
            .fineweb_edu, .math, .multilingual => .canonical_url,
            .dolma_prose => .document_id,
        };
        var found_conf: usize = 0;
        var found_dev: usize = 0;
        var probe: usize = 0;
        // Pick 3 confirmation groups (1 long contiguous, 2 shorter to exercise packing honesty) + 1 dev group
        while (found_conf < 3 or found_dev < 1) : (probe += 1) {
            const raw_gk = switch (gkind) {
                .canonical_url => try std.fmt.allocPrint(allocator, "https://example-{s}.org/doc/{d}", .{ @tagName(dom), probe }),
                .repo_name => try std.fmt.allocPrint(allocator, "org-{s}/repo-{d}", .{ @tagName(dom), probe }),
                .conversation_tree_id => try std.fmt.allocPrint(allocator, "tree-{s}-{d}", .{ @tagName(dom), probe }),
                .document_id => try std.fmt.allocPrint(allocator, "book-{s}-{d}", .{ @tagName(dom), probe }),
            };
            defer allocator.free(raw_gk);
            const ck = try p5c.canonicalizeGroupKey(allocator, gkind, raw_gk);
            defer allocator.free(ck);
            const part = p5c.assignPhase5Partition(p5cb.DEFAULT_CONFIRM_SPLIT_SEED, dom, gkind, ck);
            if (part == .confirmation and found_conf < 3) {
                found_conf += 1;
            } else if (part == .development and found_dev < 1) {
                found_dev += 1;
            } else {
                continue;
            }

            global_seed += 1;
            const is_long_doc = (part == .confirmation and found_conf == 1 and dom == .dolma_prose);
            const repeat_n: usize = if (is_long_doc) 28 else if (part == .confirmation and found_conf == 1) 12 else 6;

            if (dom == .chat) {
                var u_buf: std.ArrayList(u8) = .empty;
                defer u_buf.deinit(allocator);
                var a_buf: std.ArrayList(u8) = .empty;
                defer a_buf.deinit(allocator);
                try u_buf.print(allocator, "Explain operational dossier {d} for {s}: ", .{ global_seed, raw_gk });
                try a_buf.print(allocator, "Detailed verification summary {d} for {s}: ", .{ global_seed, raw_gk });
                for (0..repeat_n) |ri| {
                    const w1 = vocab_words[(global_seed * 7 + ri * 3) % vocab_words.len];
                    const w2 = vocab_words[(global_seed * 11 + ri * 5 + 1) % vocab_words.len];
                    try u_buf.print(allocator, "{s}-{d}-{s} ", .{ w1, global_seed * 100 + ri, w2 });
                    try a_buf.print(allocator, "metric_{s}_{d}_{s} confirmed; ", .{ w2, global_seed * 200 + ri, w1 });
                }
                const turns = try allocator.alloc(p5c.ChatTurn, 2);
                const strs = try allocator.alloc([]u8, 2);
                strs[0] = try u_buf.toOwnedSlice(allocator);
                strs[1] = try a_buf.toOwnedSlice(allocator);
                turns[0] = .{ .role = .user, .content = strs[0], .reasoning_content = null };
                turns[1] = .{ .role = .assistant, .content = strs[1], .reasoning_content = null };

                try cands.append(allocator, .{
                    .doc_id = try std.fmt.allocPrint(allocator, "fresh_{s}_{d}", .{ @tagName(dom), global_seed }),
                    .group_kind = gkind,
                    .raw_group_key = try allocator.dupe(u8, raw_gk),
                    .source_label = try allocator.dupe(u8, "OpenAssistant/oasst1"),
                    .source_revision = try allocator.dupe(u8, "rev_test"),
                    .license = try allocator.dupe(u8, "apache-2.0"),
                    .domain = dom,
                    .raw_text = try allocator.alloc(u8, 0),
                    .chat_turns = turns,
                    .chat_turn_strings = strs,
                });
            } else {
                var t_buf: std.ArrayList(u8) = .empty;
                defer t_buf.deinit(allocator);
                try t_buf.print(allocator, "Fresh document {d} in {s} group {s}: ", .{ global_seed, @tagName(dom), raw_gk });
                for (0..repeat_n) |ri| {
                    const w1 = vocab_words[(global_seed * 5 + ri * 7) % vocab_words.len];
                    const w2 = vocab_words[(global_seed * 13 + ri * 3 + 2) % vocab_words.len];
                    const w3 = vocab_words[(global_seed * 17 + ri * 11 + 5) % vocab_words.len];
                    try t_buf.print(allocator, "{s} {s} {d} {s} sector_{d}. ", .{ w1, w2, global_seed * 313 + ri * 17, w3, ri });
                }
                try cands.append(allocator, .{
                    .doc_id = try std.fmt.allocPrint(allocator, "fresh_{s}_{d}", .{ @tagName(dom), global_seed }),
                    .group_kind = gkind,
                    .raw_group_key = try allocator.dupe(u8, raw_gk),
                    .source_label = try std.fmt.allocPrint(allocator, "src_{s}", .{@tagName(dom)}),
                    .source_revision = try allocator.dupe(u8, "rev_test"),
                    .license = try allocator.dupe(u8, "odc-by"),
                    .domain = dom,
                    .raw_text = try t_buf.toOwnedSlice(allocator),
                    .canonical_url_opt = if (gkind == .canonical_url) try allocator.dupe(u8, raw_gk) else null,
                });
            }
        }
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/p5_confirm_store", .{tmp.sub_path});
    defer allocator.free(out_dir);

    // Custom suites:
    // - `short_mix`: p=16, h=32 (48 tok), balanced, allow_packed=true -> gets both contiguous & packed if needed
    // - `long_contig`: p=128, h=64 (192 tok), allow_packed=false -> ONLY genuinely contiguous docs (dolma_prose long doc)
    // - `ultra_long_unavailable`: p=4096, h=256, allow_packed=false -> honestly 0 windows (NEVER fakes packing!)
    const test_suites = [_]p5cb.CustomSuiteSpec{
        .{ .name = "short_mix", .prompt_len = 16, .cont_len = 32, .target_windows = 12, .min_required_windows = 6, .per_domain_balanced = true, .allow_packed = true },
        .{ .name = "long_contig", .prompt_len = 128, .cont_len = 64, .target_windows = 4, .min_required_windows = 1, .per_domain_balanced = false, .allow_packed = false },
        .{ .name = "ultra_long_unavailable", .prompt_len = 4096, .cont_len = 256, .target_windows = 4, .min_required_windows = 4, .per_domain_balanced = false, .allow_packed = false },
    };

    var summary = try p5cb.buildConfirmationCorpusFromDocs(
        allocator,
        io,
        .{
            .out_dir = out_dir,
            .seal_readonly = false,
            .verify_jinja_parity = (tmpl_opt != null),
            .custom_suites = &test_suites,
        },
        &prior,
        cands.items,
        &bpe,
        if (tmpl_opt) |*t| t else null,
        assets,
        &.{},
    );
    defer summary.deinit();

    // Verify all 4 prior traps were rejected (prior_doc_id, prior_norm_hash, minhash near-dup, 13-token shingle containment)!
    try testing.expectEqual(@as(usize, 1), summary.rejected_prior_doc_id);
    try testing.expectEqual(@as(usize, 1), summary.rejected_prior_norm_hash);
    try testing.expectEqual(@as(usize, 1), summary.rejected_minhash_dup);
    try testing.expectEqual(@as(usize, 1), summary.rejected_shingle_dup);

    // Verify contiguous-vs-packed honesty:
    // - `long_contig` has >= 1 contiguous window and STRICTLY 0 packed windows
    // - `ultra_long_unavailable` has 0 windows, 0 packed windows, `emitted_in_manifest == false`
    try testing.expect(summary.suite_stats[0].actual_windows >= 6);
    try testing.expect(summary.suite_stats[1].contiguous_windows >= 1);
    try testing.expectEqual(@as(usize, 0), summary.suite_stats[1].packed_windows);
    try testing.expectEqual(@as(usize, 0), summary.suite_stats[2].actual_windows);
    try testing.expectEqual(@as(usize, 0), summary.suite_stats[2].packed_windows);
    try testing.expect(!summary.suite_stats[2].emitted_in_manifest);

    // Verify `phase5_corpus_manifest.json` contains zero raw candidate text
    const corp_man_bytes = try std.Io.Dir.cwd().readFileAlloc(io, summary.corpus_manifest_path, allocator, .unlimited);
    defer allocator.free(corp_man_bytes);
    try testing.expect(std.mem.indexOf(u8, corp_man_bytes, "Fresh document") == null);
    try testing.expect(std.mem.indexOf(u8, corp_man_bytes, "group_disjointness_verified") != null);

    // Generate canonical `phase5_promotion_lock.json` and verify round-trip with `phase5_corpus.loadAndVerifyPhase5ConfirmationSuite`!
    const lock_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/phase5_promotion_lock.json", .{tmp.sub_path});
    defer allocator.free(lock_path);
    const ledger_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/p5_confirm_ledger.jsonl", .{tmp.sub_path});
    defer allocator.free(ledger_path);

    const native_id = p5l.RfrtIdentity{
        .full_sha256 = fillHex('a'),
        .manifest_sha256 = fillHex('b'),
        .byte_size = 1024,
        .arch_kind = .qwen38_hybrid_photon,
    };
    const cand_id = p5l.RfrtIdentity{
        .full_sha256 = fillHex('c'),
        .manifest_sha256 = fillHex('d'),
        .byte_size = 2048,
        .arch_kind = .photon_hierarchical,
    };
    const op_lock = makeValidOpLock(2026_1216);

    const gen_lock = try p5cb.generatePromotionLockFile(allocator, io, .{
        .confirm_manifest_path = summary.confirm_manifest_path,
        .sources_manifest_path = summary.sources_manifest_path,
        .out_lock_path = lock_path,
        .build_git_sha = "c00727d1234567890abcdef",
        .build_flags = "ReleaseFast,metal4.0,arm64-macos26",
        .binary_sha256 = fillHex('e'),
        .native_rfrt_identity = native_id,
        .candidate_rfrt_identity = cand_id,
        .assets = assets,
        .dev_selection_criterion = "min_5dom_dev_ppl_16k_under_256mib",
        .op = op_lock,
        .expected_run_id = "p5_confirm_g7_001",
        .expected_ledger_path = ledger_path,
    });
    try testing.expectEqual(@as(usize, 2), gen_lock.suite_count);
    try testing.expectEqualStrings(&summary.confirm_manifest_sha256, &gen_lock.confirm_manifest_sha256);

    var loaded_lock = try p5l.loadAndVerifyPromotionLockFile(allocator, io, lock_path);
    defer loaded_lock.deinit();
    try testing.expectEqualStrings(&gen_lock.canonical_sha256, &loaded_lock.canonical_sha256);

    // Full fail-closed round-trip verification via `loadAndVerifyPhase5ConfirmationSuite`!
    const rt_params = p5c.LockRuntimeParams{
        .build_git_sha = "c00727d1234567890abcdef",
        .build_flags = "ReleaseFast,metal4.0,arm64-macos26",
        .binary_sha256 = fillHex('e'),
        .native_rfrt_full_sha256 = native_id.full_sha256,
        .native_rfrt_manifest_sha256 = native_id.manifest_sha256,
        .candidate_rfrt_full_sha256 = cand_id.full_sha256,
        .candidate_rfrt_manifest_sha256 = cand_id.manifest_sha256,
        .dev_selection_criterion = "min_5dom_dev_ppl_16k_under_256mib",
        .source_manifest_sha256 = gen_lock.source_manifest_sha256,
        .op = op_lock,
        .run_id = "p5_confirm_g7_001",
        .ledger_path = ledger_path,
    };
    var verified_suite = try p5c.loadAndVerifyPhase5ConfirmationSuite(
        allocator,
        io,
        summary.confirm_manifest_path,
        "short_mix",
        assets,
        &loaded_lock,
        &rt_params,
    );
    defer verified_suite.deinit();
    try testing.expectEqualStrings(&gen_lock.canonical_sha256, &verified_suite.ticket.lock_canonical_sha256);
    try testing.expect(verified_suite.suite.windows.len >= 6);

    // Verify subset attempt fails closed!
    var bad_subset = rt_params;
    bad_subset.eval_windows_limit = 1;
    try testing.expectError(
        error.IncompleteConfirmationSubsetForbidden,
        p5c.loadAndVerifyPhase5ConfirmationSuite(
            allocator,
            io,
            summary.confirm_manifest_path,
            "short_mix",
            assets,
            &loaded_lock,
            &bad_subset,
        ),
    );

    // Verify drafter=true fails closed!
    var bad_drafter = rt_params;
    bad_drafter.op.load_drafter = true;
    try testing.expectError(
        error.DrafterMustBeDisabled,
        p5c.loadAndVerifyPhase5ConfirmationSuite(
            allocator,
            io,
            summary.confirm_manifest_path,
            "short_mix",
            assets,
            &loaded_lock,
            &bad_drafter,
        ),
    );

    // Verify `generatePromotionLockFile` itself rejects `load_drafter = true`
    var bad_op = op_lock;
    bad_op.load_drafter = true;
    try testing.expectError(error.DrafterMustBeDisabled, p5cb.generatePromotionLockFile(allocator, io, .{
        .confirm_manifest_path = summary.confirm_manifest_path,
        .sources_manifest_path = summary.sources_manifest_path,
        .out_lock_path = lock_path,
        .build_git_sha = "c00727d1234567890abcdef",
        .build_flags = "ReleaseFast",
        .binary_sha256 = fillHex('e'),
        .native_rfrt_identity = native_id,
        .candidate_rfrt_identity = cand_id,
        .assets = assets,
        .dev_selection_criterion = "crit",
        .op = bad_op,
        .expected_run_id = "r1",
        .expected_ledger_path = ledger_path,
    }));

    // Verify zero-overlap proof fields are strictly zero for clean confirmation windows
    try testing.expect(summary.zero_overlap.windows_checked >= 7);
    try testing.expectEqual(@as(usize, 0), summary.zero_overlap.shared_doc_ids);
    try testing.expectEqual(@as(usize, 0), summary.zero_overlap.shared_group_keys);
    try testing.expectEqual(@as(usize, 0), summary.zero_overlap.shared_norm_hashes);
    try testing.expectEqual(@as(usize, 0), summary.zero_overlap.exact_shingle13_total_hits);
    try testing.expectEqual(@as(usize, 0), summary.zero_overlap.shingle_overlap_violations);

    // Multi-run qualified run_id + OP-P5-Bal validation through G7 capability verifier (including seed=42!)
    const lock_seed42_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/phase5_promo_lock_s42.json", .{tmp.sub_path});
    defer allocator.free(lock_seed42_path);
    const op_s42 = makeValidOpLock(42);
    const gen_s42 = try p5cb.generatePromotionLockFile(allocator, io, .{
        .confirm_manifest_path = summary.confirm_manifest_path,
        .sources_manifest_path = summary.sources_manifest_path,
        .out_lock_path = lock_seed42_path,
        .build_git_sha = "c00727d1234567890abcdef",
        .build_flags = "ReleaseFast,metal4.0",
        .binary_sha256 = fillHex('e'),
        .native_rfrt_identity = native_id,
        .candidate_rfrt_identity = cand_id,
        .assets = assets,
        .dev_selection_criterion = "min_5dom_dev_ppl_16k_under_256mib",
        .op = op_s42,
        .expected_run_id = "p5_confirm_master",
        .expected_ledger_path = ledger_path,
    });

    const g7_ok = p5cap.G7CapabilityCliConfig{
        .partition = .confirmation,
        .promotion_lock_path = lock_seed42_path,
        .ledger_out_path = ledger_path,
        .run_id = "p5_confirm_master:g7_capability",
        .eval_limit = 0,
        .recall_k = 16,
        .bg_mode = .hier_adaptive,
        .bg_adaptive_top_m = 32,
        .router_mode = .mean_key_q,
        .router_refresh_interval = 16,
        .router_inv_temp = 4.0,
        .router_min_layer_frac = 0.35,
        .use_fused_hint8_decode = true,
        .recall_repr_mode = .compressed_kv_int8,
        .recall_halo_blocks = 1,
        .recall_kv_cache_cap_mib = 256,
        .native_kv_precision = .f32,
        .p5_prefill_mode = .causal_group_frontier,
        .p5_group_q = 64,
        .p5_swa_w = 512,
        .p5_router_mode = .legacy,
        .p5_cache_policy = .stratified_coverage,
        .p5_miss_policy = .demote_to_bg_summary,
        .release_lower_enc_weights = true,
        .seed = 42,
        .load_drafter = false,
    };
    const g7_sha = (try p5cap.validateG7CapabilityPolicy(allocator, io, g7_ok, assets)).?;
    try testing.expectEqualStrings(&gen_s42.canonical_sha256, &g7_sha);

    // Tampered OP-P5 fields + empty suffix + duplicate ledger run_id MUST fail closed!
    {
        var bad = g7_ok;
        bad.p5_swa_w = 128;
        try testing.expectError(error.OperatingPointMismatch, p5cap.validateG7CapabilityPolicy(allocator, io, bad, assets));
    }
    {
        var bad = g7_ok;
        bad.p5_group_q = 32;
        try testing.expectError(error.OperatingPointMismatch, p5cap.validateG7CapabilityPolicy(allocator, io, bad, assets));
    }
    {
        var bad = g7_ok;
        bad.p5_cache_policy = .recency_ring;
        try testing.expectError(error.OperatingPointMismatch, p5cap.validateG7CapabilityPolicy(allocator, io, bad, assets));
    }
    {
        var bad = g7_ok;
        bad.p5_miss_policy = .stateless_halo_fallback;
        try testing.expectError(error.OperatingPointMismatch, p5cap.validateG7CapabilityPolicy(allocator, io, bad, assets));
    }
    {
        var bad = g7_ok;
        bad.release_lower_enc_weights = false;
        try testing.expectError(error.OperatingPointMismatch, p5cap.validateG7CapabilityPolicy(allocator, io, bad, assets));
    }
    {
        var bad = g7_ok;
        bad.run_id = "p5_confirm_master:";
        try testing.expectError(error.RunIdMismatch, p5cap.validateG7CapabilityPolicy(allocator, io, bad, assets));
    }
    try p5l.appendLedgerLineAtomic(allocator, io, ledger_path, "{\"run_id\":\"p5_confirm_master:g7_capability\",\"status\":\"PASS\"}", true);
    try testing.expectError(error.DuplicateLedgerRunId, p5cap.validateG7CapabilityPolicy(allocator, io, g7_ok, assets));

    // Also verify `runGeneratePromotionLockCli` end-to-end with real on-disk synthetic RFRTs,
    // binary path, required_suites_csv filtering, explicit tokenizer/chat-template paths, and OP-P5-Bal round-trip!
    {
        const cli_meta = try model.HierarchyMeta.initUniform(.{
            .vocab_size = 16,
            .enc_embed_dim = 4,
            .hidden_dim = 8,
            .d_ff = 16,
            .n_heads = 2,
            .n_kv_heads = 2,
            .head_dim = 4,
            .n_layers = 1,
            .chunk_sizes = &.{2},
            .prefix_lens = &.{1},
        });
        const nat_rfrt_p = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/cli_nat.rfrt", .{tmp.sub_path});
        defer allocator.free(nat_rfrt_p);
        const cand_rfrt_p = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/cli_cand.rfrt", .{tmp.sub_path});
        defer allocator.free(cand_rfrt_p);
        const cli_bin_p = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/cli_eval_bin", .{tmp.sub_path});
        defer allocator.free(cli_bin_p);
        const cli_lock_p = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/cli_promo_lock.json", .{tmp.sub_path});
        defer allocator.free(cli_lock_p);

        const nb = try model.serializeSyntheticFixture(allocator, cli_meta, 501);
        defer allocator.free(nb);
        const cb = try model.serializeSyntheticFixture(allocator, cli_meta, 502);
        defer allocator.free(cb);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = nat_rfrt_p, .data = nb });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cand_rfrt_p, .data = cb });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cli_bin_p, .data = "REFRACT-CLI-BIN" });

        // Only run CLI generator against the real HF dir when available (matching `assets` in confirm_manifest.json).
        if (findLocalQwen38Dir(io)) |qdir| {
            const exp_tok_p = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{qdir});
            defer allocator.free(exp_tok_p);
            const exp_tmpl_p = try std.fmt.allocPrint(allocator, "{s}/chat_template.jinja", .{qdir});
            defer allocator.free(exp_tmpl_p);

            var out_buf: [4096]u8 = undefined;
            var out_w = std.Io.Writer.fixed(&out_buf);
            const cli_gen = try p5cb.runGeneratePromotionLockCli(allocator, io, .{
                .hf_dir = qdir,
                .confirm_manifest_path = summary.confirm_manifest_path,
                .sources_manifest_path = summary.sources_manifest_path,
                .out_lock_path = cli_lock_p,
                .required_suites_csv = "short_mix",
                .binary_path = cli_bin_p,
                .build_git_sha = "e8c9b3d91234567890",
                .build_flags = "ReleaseFast,metal4.0",
                .native_rfrt_path = nat_rfrt_p,
                .candidate_rfrt_path = cand_rfrt_p,
                .tokenizer_json_path = exp_tok_p,
                .chat_template_path = exp_tmpl_p,
                .dev_selection_criterion = "OP-P5-Bal_pareto",
                .op = op_s42,
                .expected_run_id = "p5_cli_master",
                .expected_ledger_path = ledger_path,
            }, &out_w);
            try testing.expectEqual(@as(usize, 1), cli_gen.suite_count);

            var reloaded = try p5l.loadAndVerifyPromotionLockFile(allocator, io, cli_lock_p);
            defer reloaded.deinit();
            try testing.expectEqualStrings(&cli_gen.canonical_sha256, &reloaded.canonical_sha256);
            try testing.expectEqual(@as(u32, 512), reloaded.spec.op.swa_window);
            try testing.expectEqual(@as(u32, 64), reloaded.spec.op.p5_group_q);
            try testing.expectEqualStrings("stratified_coverage", reloaded.spec.op.p5_cache_policy);
            try testing.expectEqualStrings("demote_to_bg_summary", reloaded.spec.op.p5_miss_policy);
            try testing.expect(reloaded.spec.op.release_lower_enc_weights);

            // Reject phase4_ledger.jsonl as expected_ledger_path!
            try testing.expectError(error.Phase4LedgerProtected, p5cb.runGeneratePromotionLockCli(allocator, io, .{
                .hf_dir = qdir,
                .confirm_manifest_path = summary.confirm_manifest_path,
                .sources_manifest_path = summary.sources_manifest_path,
                .out_lock_path = cli_lock_p,
                .binary_path = cli_bin_p,
                .build_git_sha = "e8c9b3d91234567890",
                .build_flags = "ReleaseFast",
                .native_rfrt_path = nat_rfrt_p,
                .candidate_rfrt_path = cand_rfrt_p,
                .dev_selection_criterion = "OP-P5-Bal_pareto",
                .op = op_s42,
                .expected_run_id = "p5_cli_master",
                .expected_ledger_path = "docs/experiments/wsp/phase4_ledger.jsonl",
            }, &out_w));
        }
    }
}

test "AWSP-P5-G7-CONFIRM-CAP-5: p5_acq_dir multi-dir inventory & exclusion of P1-P4 prior docs without mutating P4" {
    const allocator = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const p4_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/refract-phase4", .{tmp.sub_path});
    defer allocator.free(p4_dir);
    const p5_acq = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/refract-phase5/acquisition", .{tmp.sub_path});
    defer allocator.free(p5_acq);
    const p3_fw = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/fineweb-edu-qwen38", .{tmp.sub_path});
    defer allocator.free(p3_fw);

    const p4_man = try std.fmt.allocPrint(allocator, "{s}/manifests", .{p4_dir});
    defer allocator.free(p4_man);
    const p4_fw = try std.fmt.allocPrint(allocator, "{s}/acquisition/fineweb_edu_fresh", .{p4_dir});
    defer allocator.free(p4_fw);
    const p5_fw = try std.fmt.allocPrint(allocator, "{s}/fineweb_edu_fresh", .{p5_acq});
    defer allocator.free(p5_fw);
    const p5_fm = try std.fmt.allocPrint(allocator, "{s}/finemath_4plus", .{p5_acq});
    defer allocator.free(p5_fm);
    const p5_fw2 = try std.fmt.allocPrint(allocator, "{s}/fineweb2", .{p5_acq});
    defer allocator.free(p5_fw2);

    try std.Io.Dir.cwd().createDirPath(io, p4_man);
    try std.Io.Dir.cwd().createDirPath(io, p4_fw);
    try std.Io.Dir.cwd().createDirPath(io, p5_fw);
    try std.Io.Dir.cwd().createDirPath(io, p5_fm);
    try std.Io.Dir.cwd().createDirPath(io, p5_fw2);
    try std.Io.Dir.cwd().createDirPath(io, p3_fw);

    const p4_seen_text = "Phase four prior fineweb educational essay describing coastal marine botany, kelp forest nutrient cycling, and cold current upwelling along rocky northern archipelagos across seasonal tides and temperate shelves.";
    const p4_hash = p4c.digestToHex(p4c.normalizeTextHash(p4_seen_text));
    const p4_docs_line = try std.fmt.allocPrint(
        allocator,
        "{{\"doc_id\":\"fw:fw_fresh_200000.json:0\",\"domain\":\"fineweb_edu\",\"partition\":\"confirmation\",\"source\":\"fineweb-edu\",\"token_offset\":0,\"token_len\":40,\"text_sha256\":\"{s}\"}}\n",
        .{p4_hash},
    );
    defer allocator.free(p4_docs_line);
    const docs_jsonl_path = try std.fmt.allocPrint(allocator, "{s}/documents.jsonl", .{p4_man});
    defer allocator.free(docs_jsonl_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = docs_jsonl_path, .data = p4_docs_line });

    // P4 cached page containing the already-used P4 doc
    const p4_page_path = try std.fmt.allocPrint(allocator, "{s}/fw_fresh_200000.json", .{p4_fw});
    defer allocator.free(p4_page_path);
    const p4_page = try std.fmt.allocPrint(
        allocator,
        "{{\"rows\":[{{\"row\":{{\"url\":\"https://p4-seen.example.org/kelp\",\"text\":\"{s}\"}}}}]}}",
        .{p4_seen_text},
    );
    defer allocator.free(p4_page);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p4_page_path, .data = p4_page });

    // P5 fresh acquisition pages: 1 duplicate of P4 (must be excluded!) + 1 genuinely fresh doc per domain (>= 200 bytes)
    const p5_fw_path = try std.fmt.allocPrint(allocator, "{s}/fw_p5_300000.json", .{p5_fw});
    defer allocator.free(p5_fw_path);
    const p5_fw_json = try std.fmt.allocPrint(
        allocator,
        "{{\"rows\":[{{\"row\":{{\"url\":\"https://dup-copy.example.org/kelp\",\"text\":\"{s}\"}}}},{{\"row\":{{\"url\":\"https://fresh-p5.example.org/glacier\",\"text\":\"Alpine glacier hydrology study measuring meltwater runoff conductivity, moraine sediment transport, and subglacial drainage channels through granite valleys during late summer ablation cycles across twenty-four monitored high-altitude stations.\"}}}}]}}",
        .{p4_seen_text},
    );
    defer allocator.free(p5_fw_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p5_fw_path, .data = p5_fw_json });

    const p5_fm_path = try std.fmt.allocPrint(allocator, "{s}/fm4p_p5_100000.json", .{p5_fm});
    defer allocator.free(p5_fm_path);
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = p5_fm_path,
        .data = "{\"rows\":[{\"row\":{\"url\":\"https://fresh-math.example.org/galois\",\"text\":\"Consider a finite separable field extension L over K with Galois group G. By the fundamental theorem of Galois theory, intermediate subfields correspond bijectively to subgroups of G under inclusion reversal, and normal subgroups correspond to normal intermediate extensions.\"}}]}",
    });

    const p5_fw2_path = try std.fmt.allocPrint(allocator, "{s}/fw2_p5_deu_Latn_50000.json", .{p5_fw2});
    defer allocator.free(p5_fw2_path);
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = p5_fw2_path,
        .data = "{\"rows\":[{\"row\":{\"language\":\"deu\",\"url\":\"https://fresh-de.example.org/alpen\",\"text\":\"Die geologische Entwicklung der Ostalpen zeigt ausgepraegte Faltungen mesozoischer Kalksteine sowie kristalline Deckenueberschiebungen ueber mehrere tektonische Phasen hinweg, begleitet von ausgedehnten Metamorphosen und spaeteren Eiszeiten.\"}}]}",
    });

    // P3 prior page to verify `loadPhase3JsonDir` exclusion
    const p3_page_path = try std.fmt.allocPrint(allocator, "{s}/fw_00000.json", .{p3_fw});
    defer allocator.free(p3_page_path);
    const p3_text = "Phase three historical telemetry document about estuarine salinity gradients and brackish sediment stratification across tidal marshes.";
    const p3_json = try std.fmt.allocPrint(
        allocator,
        "{{\"rows\":[{{\"row\":{{\"url\":\"https://p3-prior.example.org/estuary\",\"text\":\"{s}\"}}}}]}}",
        .{p3_text},
    );
    defer allocator.free(p3_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p3_page_path, .data = p3_json });

    var bpe_opt: ?model.BpeTokenizer = null;
    defer if (bpe_opt) |*b| b.deinit();
    if (findLocalQwen38Dir(io)) |qdir| {
        const tok_p = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{qdir});
        defer allocator.free(tok_p);
        const tb = try std.Io.Dir.cwd().readFileAlloc(io, tok_p, allocator, .unlimited);
        defer allocator.free(tb);
        bpe_opt = try model.BpeTokenizer.initFromJsonBytes(allocator, tb);
    }

    // Verify `inventoryLocalUnusedAcquisition` sees fresh P5 docs AND excludes both P4 doc_id & P4 norm hash copies!
    const inv = try p5cb.inventoryLocalUnusedAcquisition(allocator, io, p4_dir, .{
        .bpe = if (bpe_opt) |*b| b else null,
        .p5_acq_dir = p5_acq,
        .scan_dolma_gz = false,
    });
    try testing.expectEqual(@as(usize, 1), inv.prior_docs_loaded);
    try testing.expectEqual(@as(usize, 1), inv.per_domain[p4c.DomainKind.fineweb_edu.idx()].unseen_total);
    try testing.expectEqual(@as(usize, 2), inv.per_domain[p4c.DomainKind.fineweb_edu.idx()].prior_or_dup_excluded);
    try testing.expectEqual(@as(usize, 1), inv.per_domain[p4c.DomainKind.math.idx()].unseen_total);
    try testing.expectEqual(@as(usize, 1), inv.per_domain[p4c.DomainKind.multilingual.idx()].unseen_total);

    // Verify `PriorExclusionIndex.loadPhase3JsonDir` excludes P3 text + canonical URL + shingles
    var prior = p5cb.PriorExclusionIndex.init(allocator);
    defer prior.deinit();
    const p3_loaded = try prior.loadPhase3JsonDir(io, if (bpe_opt) |*b| b else null, p3_fw);
    try testing.expectEqual(@as(usize, 1), p3_loaded);
    try testing.expect(prior.isExcluded(null, "p3-prior.example.org/estuary", null));
    try testing.expect(prior.isExcluded(null, null, p3_text));
    if (bpe_opt != null) {
        try testing.expectEqual(@as(usize, 1), prior.prior_token_slices.items.len);
    }
}
