const std = @import("std");
const Io = std.Io;
const testing = std.testing;
const refract = @import("refract");

const cli = refract.cli;
const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const training = refract.training;
const serve = refract.serve;

fn initTinyServeFixture(
    allocator: std.mem.Allocator,
    device: *metal.Device,
    sparse_recall_k: u32,
) !metal.MetalPhotonWeights {
    var cfg = photon.PhotonConfig{
        .num_levels = 2,
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .d_0_enc = 8,
        .d_model = 16,
        .d_ff = 32,
        .n_heads = 2,
        .n_kv_heads = 2,
        .head_dim = 8,
        .n_layers = 1,
        .chunker_type = .rmsnorm_linear,
        .start_latent_mode = .learned,
        .local_swa_window = 16,
        .sparse_recall_top_k = sparse_recall_k,
        .lightning_indexer_dim = 8,
        .lightning_indexer_heads = 2,
    };
    cfg.chunk_sizes[0] = 2;
    cfg.chunk_sizes[1] = 2;
    cfg.prefix_lens[0] = 2;
    cfg.prefix_lens[1] = 2;
    try cfg.validate();

    var host_w = try training.trainer.initTrainablePhotonWeights(allocator, cfg, 20261211);
    defer host_w.deinit();

    return metal.MetalPhotonWeights.uploadFromPhotonWeights(allocator, device, &host_w, .{});
}

fn sendRawHttpRequest(
    allocator: std.mem.Allocator,
    io: Io,
    port: u16,
    raw_req: []const u8,
) ![]u8 {
    const addr = try Io.net.IpAddress.parse("127.0.0.1", port);
    const stream = try addr.connect(io, .{ .mode = .stream, .protocol = .tcp });
    defer stream.close(io);

    var wbuf: [4096]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    try sw.interface.writeAll(raw_req);
    try sw.interface.flush();

    var rbuf: [4096]u8 = undefined;
    var sr = stream.reader(io, &rbuf);

    var resp: std.ArrayList(u8) = .empty;
    errdefer resp.deinit(allocator);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = sr.interface.readSliceShort(&chunk) catch break;
        if (n == 0) break;
        try resp.appendSlice(allocator, chunk[0..n]);
    }
    return resp.toOwnedSlice(allocator);
}

fn httpBodySlice(raw_resp: []const u8) ![]const u8 {
    const sep = std.mem.indexOf(u8, raw_resp, "\r\n\r\n") orelse return error.InvalidHttpResponse;
    return raw_resp[sep + 4 ..];
}

/// Deterministic greedy simulator over a `ConstrainedJsonMask` using synthetic logits biased
/// toward arbitrary byte preferences to verify schema invariants without GPU dependency.
fn simulateConstrainedDecode(
    allocator: std.mem.Allocator,
    tok: *const model.Tokenizer,
    mask: *serve.ConstrainedJsonMask,
    max_steps: usize,
    bias_seed: u64,
) ![]u8 {
    const vocab_size = tok.vocabSize();
    const logits = try allocator.alloc(f32, vocab_size);
    defer allocator.free(logits);

    var prng = std.Random.DefaultPrng.init(bias_seed);
    const rand = prng.random();

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);

    for (0..max_steps) |_| {
        for (logits) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
        mask.applyMask(logits);

        var best_id: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, idx| {
            if (v > best_val) {
                best_val = v;
                best_id = @intCast(idx);
            }
        }
        // Invariant: masking must NEVER deadlock to all -inf.
        try testing.expect(std.math.isFinite(best_val));
        if (tok.eosId() != null and best_id == tok.eosId().?) break;

        mask.advanceToken(best_id);
        try ids.append(allocator, best_id);
        if (mask.isComplete()) break;
    }

    return tok.decodeWithOptions(allocator, ids.items, .{ .skip_special_tokens = true });
}

test "SERVE-HARDEN-1: Full JSON Schema constrained decoding (required, additionalProperties:false, nested object/array/int/bool/enum, tool args schema, reasoning-aware <think>)" {
    const allocator = testing.allocator;
    const tok = model.Tokenizer.byteTokenizer();
    var vocab_table = try serve.VocabByteTable.init(allocator, &tok);
    defer vocab_table.deinit();

    // 1. Rich nested schema: required keys, additionalProperties:false, integer, boolean, enum,
    //    maxLength, nested object, array with items & maxItems!
    const schema_json =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "status": { "type": "string", "enum": ["ok", "error"] },
        \\    "count": { "type": "integer" },
        \\    "active": { "type": "boolean" },
        \\    "tag": { "type": "string", "maxLength": 6 },
        \\    "items": {
        \\      "type": "array",
        \\      "items": { "type": "integer" },
        \\      "maxItems": 3
        \\    },
        \\    "meta": {
        \\      "type": "object",
        \\      "properties": { "code": { "type": "integer" } },
        \\      "required": ["code"],
        \\      "additionalProperties": false
        \\    }
        \\  },
        \\  "required": ["status", "count", "active", "meta"],
        \\  "additionalProperties": false
        \\}
    ;

    for ([_]u64{ 11, 29, 73, 137 }) |seed| {
        var mask = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vocab_table, .json_schema, .{
            .root_schema_json = schema_json,
        }, 160);
        defer mask.deinit();

        const generated = try simulateConstrainedDecode(allocator, &tok, &mask, 160, seed);
        defer allocator.free(generated);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, generated, .{});
        defer parsed.deinit();
        try testing.expect(parsed.value == .object);
        const obj = parsed.value.object;

        // Required properties MUST exist with exact schema types.
        const st_v = obj.get("status") orelse return error.MissingRequiredProp;
        try testing.expect(st_v == .string);
        try testing.expect(std.mem.eql(u8, st_v.string, "ok") or std.mem.eql(u8, st_v.string, "error"));

        const cnt_v = obj.get("count") orelse return error.MissingRequiredProp;
        try testing.expect(cnt_v == .integer);

        const act_v = obj.get("active") orelse return error.MissingRequiredProp;
        try testing.expect(act_v == .bool);

        const meta_v = obj.get("meta") orelse return error.MissingRequiredProp;
        try testing.expect(meta_v == .object);
        try testing.expect(meta_v.object.get("code") != null);
        try testing.expect(meta_v.object.get("code").? == .integer);
        try testing.expectEqual(@as(usize, 1), meta_v.object.count());

        if (obj.get("tag")) |tv| {
            try testing.expect(tv == .string);
            try testing.expect((try std.unicode.utf8CountCodepoints(tv.string)) <= 6);
        }
        if (obj.get("items")) |iv| {
            try testing.expect(iv == .array);
            try testing.expect(iv.array.items.len <= 3);
            for (iv.array.items) |elem| try testing.expect(elem == .integer);
        }

        // `additionalProperties: false`: every key must be in declared set.
        var it = obj.iterator();
        while (it.next()) |kv| {
            const k = kv.key_ptr.*;
            const allowed = std.mem.eql(u8, k, "status") or
                std.mem.eql(u8, k, "count") or
                std.mem.eql(u8, k, "active") or
                std.mem.eql(u8, k, "tag") or
                std.mem.eql(u8, k, "items") or
                std.mem.eql(u8, k, "meta");
            try testing.expect(allowed);
        }
    }

    // 2. Tool-call arguments schema enforcement (`parameters_json`).
    {
        const tool_specs = [_]serve.ToolConstraintSpec{.{
            .name = "get_weather",
            .parameters_json =
            \\{"type":"object","properties":{"city":{"type":"string","enum":["Tokyo","Paris"]},"unit":{"type":"string","enum":["c","f"]}},"required":["city","unit"],"additionalProperties":false}
            ,
        }};
        var mask = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vocab_table, .tool_call_required, .{
            .tools = &tool_specs,
        }, 128);
        defer mask.deinit();

        const generated = try simulateConstrainedDecode(allocator, &tok, &mask, 128, 42);
        defer allocator.free(generated);

        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"get_weather"},
        });
        defer parser.deinit();
        var d1 = try parser.pushBytes(generated);
        defer d1.deinit(allocator);
        var d2 = try parser.finish();
        defer d2.deinit(allocator);
        const calls = if (d1.tool_calls.len > 0) d1.tool_calls else d2.tool_calls;
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("get_weather", calls[0].name);

        var p = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer p.deinit();
        const city = p.value.object.get("city").?.string;
        const unit = p.value.object.get("unit").?.string;
        try testing.expect(std.mem.eql(u8, city, "Tokyo") or std.mem.eql(u8, city, "Paris"));
        try testing.expect(std.mem.eql(u8, unit, "c") or std.mem.eql(u8, unit, "f"));
        try testing.expectEqual(@as(usize, 2), p.value.object.count());
    }

    // 3. Reasoning-aware `<think>...</think>` transition: unconstrained inside think,
    //    strictly schema-constrained immediately after `</think>`!
    {
        const simple_schema =
            \\{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}
        ;
        var mask = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vocab_table, .json_schema, .{
            .root_schema_json = simple_schema,
            .prompt_opened_think = true,
        }, 128);
        defer mask.deinit();

        try testing.expect(mask.isInThinkBlock());
        // While inside `<think>`, logits must be completely unconstrained.
        const logits = try allocator.alloc(f32, tok.vocabSize());
        defer allocator.free(logits);
        @memset(logits, 1.0);
        mask.applyMask(logits);
        for (logits) |v| try testing.expectEqual(@as(f32, 1.0), v);

        // Feed unconstrained reasoning text ending with `</think>\n`.
        const think_ids = try tok.encode(allocator, "Let me think: 2 + 2 = 4.</think>\n");
        defer allocator.free(think_ids);
        for (think_ids) |tid| mask.advanceToken(tid);

        try testing.expect(!mask.isInThinkBlock());

        // Now decode the constrained JSON payload!
        const payload = try simulateConstrainedDecode(allocator, &tok, &mask, 64, 99);
        defer allocator.free(payload);

        var p = try std.json.parseFromSlice(std.json.Value, allocator, payload, .{});
        defer p.deinit();
        try testing.expect(p.value == .object);
        try testing.expect(p.value.object.get("answer").? == .integer);
        try testing.expectEqual(@as(usize, 1), p.value.object.count());
    }
}

test "SERVE-HARDEN-2: O(N) <think>, <think:...>, and Gemma <|channel>thought reasoning separation, prompt_opened_think seeding & </think> inside tool args" {
    const allocator = testing.allocator;

    // 1. Streaming byte-by-byte `<think>...</think>` split with accurate reasoning_tokens & no duplicate deltas.
    {
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .include_chat_stops = true,
            .parse_tool_calls = false,
            .prompt_opened_think = false,
            .parse_reasoning = true,
        });
        defer parser.deinit();

        const chunks = [_][]const u8{
            "<thi", "nk>", "step 1", " + step 2", "</th", "ink>", "Final answer: 42",
        };
        var reasoning: std.ArrayList(u8) = .empty;
        defer reasoning.deinit(allocator);
        var content: std.ArrayList(u8) = .empty;
        defer content.deinit(allocator);

        for (chunks) |ch| {
            var d = try parser.pushTokenBytes(ch);
            defer d.deinit(allocator);
            try reasoning.appendSlice(allocator, d.reasoning_content);
            try content.appendSlice(allocator, d.content);
        }
        var fin = try parser.finish();
        defer fin.deinit(allocator);
        try reasoning.appendSlice(allocator, fin.reasoning_content);
        try content.appendSlice(allocator, fin.content);

        try testing.expectEqualStrings("step 1 + step 2", reasoning.items);
        try testing.expectEqualStrings("Final answer: 42", content.items);
        try testing.expect(parser.reasoningTokenCount() >= 3);
    }

    // 2. `prompt_opened_think = true` starts directly in think block; suffixed `<think:high>` & Gemma `<|channel>thought...<channel|>` work cleanly.
    {
        var p_seeded = try serve.StreamParser.initWithOptions(allocator, .{
            .prompt_opened_think = true,
            .parse_reasoning = true,
        });
        defer p_seeded.deinit();
        try testing.expect(p_seeded.isInThinkBlock());
        var d1 = try p_seeded.pushTokenBytes("pre-opened thought</think>visible");
        defer d1.deinit(allocator);
        var d2 = try p_seeded.finish();
        defer d2.deinit(allocator);
        try testing.expectEqualStrings("pre-opened thought", d1.reasoning_content);
        var vis: std.ArrayList(u8) = .empty;
        defer vis.deinit(allocator);
        try vis.appendSlice(allocator, d1.content);
        try vis.appendSlice(allocator, d2.content);
        try testing.expectEqualStrings("visible", vis.items);
    }
    {
        var p_suf = try serve.StreamParser.initWithOptions(allocator, .{ .parse_reasoning = true });
        defer p_suf.deinit();
        var d1 = try p_suf.pushBytes("<think:high>deep reasoning</think>done");
        defer d1.deinit(allocator);
        var d2 = try p_suf.finish();
        defer d2.deinit(allocator);
        try testing.expectEqualStrings("deep reasoning", d1.reasoning_content);
        var vis: std.ArrayList(u8) = .empty;
        defer vis.deinit(allocator);
        try vis.appendSlice(allocator, d1.content);
        try vis.appendSlice(allocator, d2.content);
        try testing.expectEqualStrings("done", vis.items);
    }
    {
        var p_gemma = try serve.StreamParser.initWithOptions(allocator, .{ .parse_reasoning = true });
        defer p_gemma.deinit();
        var d1 = try p_gemma.pushBytes("<|channel>thought\nchecking math<channel|>Result is 7");
        defer d1.deinit(allocator);
        var d2 = try p_gemma.finish();
        defer d2.deinit(allocator);
        try testing.expectEqualStrings("\nchecking math", d1.reasoning_content);
        var vis: std.ArrayList(u8) = .empty;
        defer vis.deinit(allocator);
        try vis.appendSlice(allocator, d1.content);
        try vis.appendSlice(allocator, d2.content);
        try testing.expectEqualStrings("Result is 7", vis.items);
    }

    // 3. `</think>` appearing inside an open tool-call argument string MUST be ignored as a think closer!
    {
        var p_tool = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"write_note"},
        });
        defer p_tool.deinit();
        const payload = "<tool_call>{\"name\":\"write_note\",\"arguments\":{\"body\":\"keep </think> literal\"}}</tool_call>";
        var d1 = try p_tool.pushBytes(payload);
        defer d1.deinit(allocator);
        var d2 = try p_tool.finish();
        defer d2.deinit(allocator);
        try testing.expectEqual(@as(usize, 1), d1.tool_calls.len);
        try testing.expectEqualStrings("write_note", d1.tool_calls[0].name);
        try testing.expect(std.mem.indexOf(u8, d1.tool_calls[0].arguments, "</think>") != null);
        try testing.expectEqual(@as(usize, 0), d1.content.len);
        try testing.expectEqual(@as(usize, 0), d2.content.len);
    }
}

test "SERVE-HARDEN-3: Multi-family tool parsing (XML before JSON + </parameter> in payload, Llama-3, Mistral, JSON repair, truncation salvage, declared-tool filter, repetition-loop guard)" {
    const allocator = testing.allocator;

    // 1. Hermes XML `<function=NAME><parameter=K>V</parameter></function>` checked BEFORE JSON,
    //    AND `</parameter>` inside file payload does NOT truncate!
    {
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"write_file"},
        });
        defer parser.deinit();

        const xml_stream =
            "<tool_call>\n" ++
            "<function=write_file>\n" ++
            "<parameter=path>demo.txt</parameter>\n" ++
            "<parameter=content>\n" ++
            "line1 </parameter> {\"name\":\"hijack\",\"arguments\":{}}\n" ++
            "</parameter>\n" ++
            "</function>\n" ++
            "</tool_call>";

        var d1 = try parser.pushBytes(xml_stream);
        defer d1.deinit(allocator);
        var d2 = try parser.finish();
        defer d2.deinit(allocator);

        try testing.expectEqual(@as(usize, 1), d1.tool_calls.len);
        try testing.expectEqualStrings("write_file", d1.tool_calls[0].name);
        var args = try std.json.parseFromSlice(std.json.Value, allocator, d1.tool_calls[0].arguments, .{});
        defer args.deinit();
        try testing.expectEqualStrings("demo.txt", args.value.object.get("path").?.string);
        const file_body = args.value.object.get("content").?.string;
        try testing.expect(std.mem.indexOf(u8, file_body, "</parameter>") != null);
        try testing.expect(std.mem.indexOf(u8, file_body, "hijack") != null);
    }

    // 2. Llama-3 `<|python_tag|>` (Python kwargs syntax & JSON syntax) + hold gate never leaks `<|python`.
    {
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"calculate"},
        });
        defer parser.deinit();

        const chunks = [_][]const u8{
            "Checking...", "<|pyth", "on_tag|>", "calculate(expression='10 + 5', exact=True)", "<|eom_id|>",
        };
        var content: std.ArrayList(u8) = .empty;
        defer content.deinit(allocator);
        var calls: std.ArrayList(serve.ParsedToolCall) = .empty;
        defer {
            for (calls.items) |*tc| tc.deinit(allocator);
            calls.deinit(allocator);
        }
        for (chunks) |ch| {
            var d = try parser.pushBytes(ch);
            defer d.deinit(allocator);
            try testing.expect(std.mem.indexOf(u8, d.content, "<|pyth") == null);
            try content.appendSlice(allocator, d.content);
            for (d.tool_calls) |tc| {
                try calls.append(allocator, .{
                    .id = try allocator.dupe(u8, tc.id),
                    .name = try allocator.dupe(u8, tc.name),
                    .arguments = try allocator.dupe(u8, tc.arguments),
                });
            }
        }
        var fin = try parser.finish();
        defer fin.deinit(allocator);
        try content.appendSlice(allocator, fin.content);

        try testing.expectEqualStrings("Checking...", content.items);
        try testing.expectEqual(@as(usize, 1), calls.items.len);
        try testing.expectEqualStrings("calculate", calls.items[0].name);
        var args = try std.json.parseFromSlice(std.json.Value, allocator, calls.items[0].arguments, .{});
        defer args.deinit();
        try testing.expectEqualStrings("10 + 5", args.value.object.get("expression").?.string);
        try testing.expect(args.value.object.get("exact").?.bool);
    }

    // 3. Mistral `[TOOL_CALLS]` array with partial `[TOOL` prefix holdback.
    {
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{ "calculate", "get_utc_time" },
        });
        defer parser.deinit();

        var d1 = try parser.pushBytes("[TOOL");
        defer d1.deinit(allocator);
        try testing.expectEqual(@as(usize, 0), d1.content.len);

        var d2 = try parser.pushBytes("_CALLS][{\"name\":\"calculate\",\"arguments\":{\"expression\":\"6*7\"}},{\"name\":\"get_utc_time\",\"arguments\":{}}]");
        defer d2.deinit(allocator);
        try testing.expectEqual(@as(usize, 2), d2.tool_calls.len);
        try testing.expectEqualStrings("calculate", d2.tool_calls[0].name);
        try testing.expectEqualStrings("get_utc_time", d2.tool_calls[1].name);
    }

    // 4. Tolerant JSON repair (raw newline control byte + trailing comma) + strict re-validation.
    {
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"echo"},
        });
        defer parser.deinit();

        const messy = "<tool_call>{\"name\":\"echo\",\"arguments\":{\"text\":\"line1\nline2\",}}</tool_call>";
        var d1 = try parser.pushBytes(messy);
        defer d1.deinit(allocator);
        try testing.expectEqual(@as(usize, 1), d1.tool_calls.len);
        try testing.expectEqualStrings("echo", d1.tool_calls[0].name);
        var args = try std.json.parseFromSlice(std.json.Value, allocator, d1.tool_calls[0].arguments, .{});
        defer args.deinit();
        try testing.expectEqualStrings("line1\nline2", args.value.object.get("text").?.string);
    }

    // 5. Truncation salvage emits `NAME + "{}"` and sets `truncated_tool_call = true`;
    //    undeclared tool names are rejected; leaked `</tool_call>` scrubbed ONLY on tools requests.
    {
        var p_trunc = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"calculate"},
        });
        defer p_trunc.deinit();
        var d1 = try p_trunc.pushBytes("<tool_call>{\"name\":\"calculate\",\"arguments\":{\"expression\":\"1+2");
        defer d1.deinit(allocator);
        var d2 = try p_trunc.finish();
        defer d2.deinit(allocator);
        try testing.expectEqual(@as(usize, 1), d2.tool_calls.len);
        try testing.expectEqualStrings("calculate", d2.tool_calls[0].name);
        try testing.expectEqualStrings("{}", d2.tool_calls[0].arguments);
        try testing.expect(d2.truncated_tool_call);
        try testing.expect(p_trunc.hadTruncatedToolCall());

        // Undeclared tool rejected -> falls back cleanly (0 tool_calls).
        var p_undecl = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"calculate"},
        });
        defer p_undecl.deinit();
        var du1 = try p_undecl.pushBytes("<tool_call>{\"name\":\"evil_exec\",\"arguments\":{}}</tool_call>");
        defer du1.deinit(allocator);
        try testing.expectEqual(@as(usize, 0), du1.tool_calls.len);

        // Scrub leaked `</tool_call>` on tools requests, preserve on non-tools requests!
        var p_scrub = try serve.StreamParser.initWithOptions(allocator, .{ .parse_tool_calls = true });
        defer p_scrub.deinit();
        var ds1 = try p_scrub.pushBytes("Answer</tool_call> ok");
        defer ds1.deinit(allocator);
        var ds2 = try p_scrub.finish();
        defer ds2.deinit(allocator);
        var sc: std.ArrayList(u8) = .empty;
        defer sc.deinit(allocator);
        try sc.appendSlice(allocator, ds1.content);
        try sc.appendSlice(allocator, ds2.content);
        try testing.expectEqualStrings("Answer ok", sc.items);

        var p_noscrub = try serve.StreamParser.initWithOptions(allocator, .{ .parse_tool_calls = false });
        defer p_noscrub.deinit();
        var dn1 = try p_noscrub.pushBytes("Tag </tool_call> literal");
        defer dn1.deinit(allocator);
        var dn2 = try p_noscrub.finish();
        defer dn2.deinit(allocator);
        var ns: std.ArrayList(u8) = .empty;
        defer ns.deinit(allocator);
        try ns.appendSlice(allocator, dn1.content);
        try ns.appendSlice(allocator, dn2.content);
        try testing.expectEqualStrings("Tag </tool_call> literal", ns.items);
    }

    // 6. Repetition-loop guard: recovers ONCE inside `<think>`, terminates cleanly in answer!
    {
        var p_think_loop = try serve.StreamParser.initWithOptions(allocator, .{
            .prompt_opened_think = true,
            .parse_reasoning = true,
            .enable_repetition_guard = true,
        });
        defer p_think_loop.deinit();

        var recovered = false;
        for (0..12) |_| {
            var d = try p_think_loop.pushBytes("Wait let me re-verify this step. ");
            defer d.deinit(allocator);
            if (d.think_loop_recovered) {
                recovered = true;
                break;
            }
        }
        try testing.expect(recovered);
        try testing.expect(!p_think_loop.isInThinkBlock());
        try testing.expect(!p_think_loop.isStopped());

        // Subsequent text now streams cleanly as answer content!
        var da = try p_think_loop.pushBytes("Final answer: 99.");
        defer da.deinit(allocator);
        var df = try p_think_loop.finish();
        defer df.deinit(allocator);
        var ans: std.ArrayList(u8) = .empty;
        defer ans.deinit(allocator);
        try ans.appendSlice(allocator, da.content);
        try ans.appendSlice(allocator, df.content);
        try testing.expectEqualStrings("Final answer: 99.", ans.items);
    }
    {
        var p_ans_loop = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .enable_repetition_guard = true,
        });
        defer p_ans_loop.deinit();

        var hit_stop = false;
        for (0..12) |_| {
            var d = try p_ans_loop.pushBytes("The answer is definitely yes. ");
            defer d.deinit(allocator);
            if (d.stopped and d.repetition_loop_detected) {
                hit_stop = true;
                break;
            }
        }
        try testing.expect(hit_stop);
        try testing.expect(p_ans_loop.wasRepetitionStopped());
    }
}

test "SERVE-HARDEN-4: Auth constant-time verification, file permission check, and Prometheus metrics billed vs computed prefill tokens" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Constant-time comparison & Bearer extraction.
    try testing.expect(serve.auth.constantTimeEql("sk-secret-123", "sk-secret-123"));
    try testing.expect(!serve.auth.constantTimeEql("sk-secret-123", "sk-secret-124"));
    try testing.expect(!serve.auth.constantTimeEql("sk-secret-123", "sk-secret-12"));
    try testing.expectEqualStrings("tok_abc", serve.auth.extractBearerToken("Bearer tok_abc").?);
    try testing.expectEqualStrings("tok_abc", serve.auth.extractBearerToken("bearer   tok_abc  ").?);
    try testing.expectEqual(@as(?[]const u8, null), serve.auth.extractBearerToken("Basic abc"));

    // 2. Authorization policy: loopback exempt unless strict; `/health` & `OPTIONS` always open.
    var st_non_strict = try serve.AuthState.initStatic(allocator, "top-secret", false);
    defer st_non_strict.deinit();
    try testing.expect(st_non_strict.authorize(.POST, "/v1/chat/completions", true, null));
    try testing.expect(!st_non_strict.authorize(.POST, "/v1/chat/completions", false, null));
    try testing.expect(st_non_strict.authorize(.POST, "/v1/chat/completions", false, "Bearer top-secret"));
    try testing.expect(st_non_strict.authorize(.GET, "/health", false, null));
    try testing.expect(st_non_strict.authorize(.OPTIONS, "/v1/chat/completions", false, null));

    var st_strict = try serve.AuthState.initStatic(allocator, "top-secret", true);
    defer st_strict.deinit();
    try testing.expect(!st_strict.authorize(.POST, "/v1/chat/completions", true, null));
    try testing.expect(!st_strict.authorize(.POST, "/v1/chat/completions", true, "Bearer wrong"));
    try testing.expect(st_strict.authorize(.POST, "/v1/chat/completions", true, "Bearer top-secret"));
    try testing.expect(st_strict.authorize(.GET, "/health", true, null));
    try testing.expect(st_strict.authorize(.OPTIONS, "/v1/chat/completions", true, null));

    // 3. `--api-key-file` rejects world-readable files (0644) and accepts 0600!
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    {
        var f_bad = try tmp.dir.createFile(io, "bad.key", .{ .permissions = @fromBackingInt(@intCast(0o644)) });
        try f_bad.writeStreamingAll(io, "my-file-secret\n");
        f_bad.close(io);
        if (std.posix.mode_t != u0) {
            try testing.expectError(error.InsecureApiKeyFilePermissions, serve.AuthState.initFromConfig(allocator, tmp.dir, io, .{
                .api_key_file = "bad.key",
                .strict = true,
            }));
        }

        var f_ok = try tmp.dir.createFile(io, "good.key", .{ .permissions = @fromBackingInt(@intCast(0o600)) });
        try f_ok.writeStreamingAll(io, "my-file-secret\n");
        f_ok.close(io);
        var loaded = try serve.AuthState.initFromConfig(allocator, tmp.dir, io, .{
            .api_key_file = "good.key",
            .strict = true,
        });
        defer loaded.deinit();
        try testing.expect(loaded.authorize(.GET, "/v1/models", true, "Bearer my-file-secret"));
    }

    // 4. MetricsRegistry: billed `prompt_tokens_total` vs computed `prefill_tokens_total`.
    var reg = serve.MetricsRegistry.init(true);
    reg.recordHttpStatus(200);
    reg.recordHttpStatus(401);
    reg.recordHttpStatus(503);
    reg.recordGenerationComplete(45, 200, 128, 32, 10, 1);
    const prom = try reg.renderPrometheus(allocator, "test-model", .{
        .active_requests = 1,
        .queued_requests = 2,
        .prefix_cache_entries = 3,
        .prefix_cache_hits = 4,
        .prefix_cache_misses = 1,
        .gpu_driver_allocated_bytes = 123456,
        .gpu_tracked_allocated_bytes = 65432,
    });
    defer allocator.free(prom);

    try testing.expect(std.mem.indexOf(u8, prom, "refract_prompt_tokens_total{model=\"test-model\"} 200") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "refract_prefill_tokens_total{model=\"test-model\"} 72") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "refract_cached_tokens_total{model=\"test-model\"} 128") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "refract_reasoning_tokens_total{model=\"test-model\"} 10") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "refract_requests_total{model=\"test-model\",status=\"401\"} 1") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "refract_requests_total{model=\"test-model\",status=\"503\"} 1") != null);
    try testing.expect(std.mem.indexOf(u8, prom, "refract_gpu_driver_allocated_bytes{model=\"test-model\"} 123456") != null);
}

test "SERVE-HARDEN-5: Loopback HTTP E2E (Jinja2 template, json_schema, SSE keepalive + include_usage, 400 validation, 503 backpressure, auth strict/non-strict, /metrics, /v1/tokenize & /v1/detokenize, 0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }

    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();

    var weights = try initTinyServeFixture(allocator, &device, 2);
    defer weights.deinit();

    const tok = model.Tokenizer.byteTokenizer();

    // Compile a real Jinja2 chat template that opens `<think>` when `enable_thinking` is true.
    const jinja_src =
        \\{%- for m in messages -%}
        \\<|im_start|>{{ m.role }}
        \\{{ m.content }}<|im_end|>
        \\{%- endfor -%}
        \\{%- if add_generation_prompt -%}
        \\<|im_start|>assistant
        \\{%- if enable_thinking %}<think>
        \\{%- endif -%}
        \\{%- endif -%}
    ;
    var chat_tmpl = try serve.ChatTemplate.compileSource(allocator, jinja_src, null, "<|im_end|>");
    defer chat_tmpl.deinit();

    // Part A: Strict auth (`--api-key-strict`), SSE keepalive, `include_usage`, `json_schema`,
    //         `400` validation (`n > 1`, `logit_bias`, deep JSON), `/v1/tokenize`, `/v1/detokenize`, `/metrics`!
    {
        var srv = try serve.RefractServer.init(allocator, io, &device, &kernels, &weights, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "refract-hardened",
            .max_concurrency = 2,
            .max_context_tokens = 1024,
            .keepalive_interval_ms = 25,
            .test_tick_delay_ms = 12,
            .kv_precision = .f32,
            .chat_template = &chat_tmpl,
            .auth = .{
                .api_key = "secret-key-xyz",
                .strict = true,
            },
            .enable_metrics = true,
        });
        defer srv.deinit();
        try srv.startBackground();
        const port = srv.boundPort();

        // 1. Auth checks: `/health` & `OPTIONS` open; `/v1/models` returns 401 without or with bad key, 200 with valid Bearer!
        {
            const rh = try sendRawHttpRequest(allocator, io, port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            defer allocator.free(rh);
            try testing.expect(std.mem.startsWith(u8, rh, "HTTP/1.1 200 OK"));

            const ro = try sendRawHttpRequest(allocator, io, port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            defer allocator.free(ro);
            try testing.expect(std.mem.startsWith(u8, ro, "HTTP/1.1 204"));

            const r401_missing = try sendRawHttpRequest(allocator, io, port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            defer allocator.free(r401_missing);
            try testing.expect(std.mem.startsWith(u8, r401_missing, "HTTP/1.1 401"));

            const r401_wrong = try sendRawHttpRequest(allocator, io, port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong\r\nConnection: close\r\n\r\n");
            defer allocator.free(r401_wrong);
            try testing.expect(std.mem.startsWith(u8, r401_wrong, "HTTP/1.1 401"));

            const r200_ok = try sendRawHttpRequest(allocator, io, port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nConnection: close\r\n\r\n");
            defer allocator.free(r200_ok);
            try testing.expect(std.mem.startsWith(u8, r200_ok, "HTTP/1.1 200 OK"));

            const r200_id = try sendRawHttpRequest(allocator, io, port, "GET /v1/models/refract-hardened HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nConnection: close\r\n\r\n");
            defer allocator.free(r200_id);
            try testing.expect(std.mem.startsWith(u8, r200_id, "HTTP/1.1 200 OK"));
            try testing.expect(std.mem.indexOf(u8, r200_id, "\"id\":\"refract-hardened\"") != null);

            const r404_id = try sendRawHttpRequest(allocator, io, port, "GET /v1/models/nonexistent HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nConnection: close\r\n\r\n");
            defer allocator.free(r404_id);
            try testing.expect(std.mem.startsWith(u8, r404_id, "HTTP/1.1 404"));
        }

        // 2. Request validation: `n > 1`, `logit_bias`, and deep JSON (> 4096) all return 400!
        {
            const bad_n = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"n\":2}";
            const req_n = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ bad_n.len, bad_n });
            defer allocator.free(req_n);
            const resp_n = try sendRawHttpRequest(allocator, io, port, req_n);
            defer allocator.free(resp_n);
            try testing.expect(std.mem.startsWith(u8, resp_n, "HTTP/1.1 400"));

            const bad_lb = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logit_bias\":{\"1\":5}}";
            const req_lb = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ bad_lb.len, bad_lb });
            defer allocator.free(req_lb);
            const resp_lb = try sendRawHttpRequest(allocator, io, port, req_lb);
            defer allocator.free(resp_lb);
            try testing.expect(std.mem.startsWith(u8, resp_lb, "HTTP/1.1 400"));

            var deep_buf: std.ArrayList(u8) = .empty;
            defer deep_buf.deinit(allocator);
            for (0..4100) |_| try deep_buf.append(allocator, '[');
            for (0..4100) |_| try deep_buf.append(allocator, ']');
            const req_deep = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ deep_buf.items.len, deep_buf.items });
            defer allocator.free(req_deep);
            const resp_deep = try sendRawHttpRequest(allocator, io, port, req_deep);
            defer allocator.free(resp_deep);
            try testing.expect(std.mem.startsWith(u8, resp_deep, "HTTP/1.1 400"));
        }

        // 3. `POST /v1/tokenize` (text + messages with Jinja2) & `POST /v1/detokenize` round-trip!
        {
            const tok_payload = "{\"text\":\"Hello Refract!\"}";
            const req_t = try std.fmt.allocPrint(allocator, "POST /v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ tok_payload.len, tok_payload });
            defer allocator.free(req_t);
            const resp_t = try sendRawHttpRequest(allocator, io, port, req_t);
            defer allocator.free(resp_t);
            try testing.expect(std.mem.startsWith(u8, resp_t, "HTTP/1.1 200 OK"));
            const tbody = try httpBodySlice(resp_t);
            var tp = try std.json.parseFromSlice(std.json.Value, allocator, tbody, .{});
            defer tp.deinit();
            try testing.expectEqual(@as(i64, 14), tp.value.object.get("count").?.integer);

            // Detokenize those exact tokens back to "Hello Refract!".
            var detok_body: std.ArrayList(u8) = .empty;
            defer detok_body.deinit(allocator);
            try detok_body.appendSlice(allocator, "{\"tokens\":");
            try serve.tool_parser.serializeJsonValue(&detok_body, allocator, tp.value.object.get("tokens").?);
            try detok_body.append(allocator, '}');
            const req_d = try std.fmt.allocPrint(allocator, "POST /v1/detokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ detok_body.items.len, detok_body.items });
            defer allocator.free(req_d);
            const resp_d = try sendRawHttpRequest(allocator, io, port, req_d);
            defer allocator.free(resp_d);
            try testing.expect(std.mem.startsWith(u8, resp_d, "HTTP/1.1 200 OK"));
            const dbody = try httpBodySlice(resp_d);
            var dp = try std.json.parseFromSlice(std.json.Value, allocator, dbody, .{});
            defer dp.deinit();
            try testing.expectEqualStrings("Hello Refract!", dp.value.object.get("text").?.string);

            // Messages tokenization through Jinja2 template with `enable_thinking: true`.
            const msg_tok = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"enable_thinking\":true}";
            const req_mt = try std.fmt.allocPrint(allocator, "POST /v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ msg_tok.len, msg_tok });
            defer allocator.free(req_mt);
            const resp_mt = try sendRawHttpRequest(allocator, io, port, req_mt);
            defer allocator.free(resp_mt);
            try testing.expect(std.mem.startsWith(u8, resp_mt, "HTTP/1.1 200 OK"));
            const mtbody = try httpBodySlice(resp_mt);
            var mtp = try std.json.parseFromSlice(std.json.Value, allocator, mtbody, .{});
            defer mtp.deinit();
            try testing.expect(mtp.value.object.get("count").?.integer > 20);
        }

        // 4. `response_format: { "type": "json_schema" }` over HTTP returns schema-valid JSON!
        {
            const js_payload =
                \\{"model":"refract-hardened","messages":[{"role":"user","content":"Return status and code."}],
                \\"response_format":{"type":"json_schema","json_schema":{"name":"reply","schema":{
                \\"type":"object","properties":{"ok":{"type":"boolean"},"n":{"type":"integer"}},"required":["ok","n"],"additionalProperties":false
                \\}}},"max_tokens":64}
            ;
            const req = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ js_payload.len, js_payload });
            defer allocator.free(req);
            const resp = try sendRawHttpRequest(allocator, io, port, req);
            defer allocator.free(resp);
            try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
            const body = try httpBodySlice(resp);
            var p = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
            defer p.deinit();
            const content_str = p.value.object.get("choices").?.array.items[0].object.get("message").?.object.get("content").?.string;
            var content_json = try std.json.parseFromSlice(std.json.Value, allocator, content_str, .{});
            defer content_json.deinit();
            try testing.expect(content_json.value == .object);
            try testing.expect(content_json.value.object.get("ok").? == .bool);
            try testing.expect(content_json.value.object.get("n").? == .integer);
            try testing.expectEqual(@as(usize, 2), content_json.value.object.count());
        }

        // 5. Streaming SSE with `stream_options.include_usage: true` & `: keepalive\n\n`!
        {
            // Uses `tool_choice: "required"` so tokens are buffered inside `<tool_call>` while
            // `test_tick_delay_ms = 12` > `keepalive_interval_ms = 25` triggers `: keepalive\n\n`!
            const sse_payload =
                \\{"model":"refract-hardened","messages":[{"role":"user","content":"Stream with usage and keepalive."}],
                \\"tools":[{"type":"function","function":{"name":"calculate","parameters":{"type":"object"}}}],
                \\"tool_choice":"required","stream":true,"stream_options":{"include_usage":true},"max_tokens":40}
            ;
            const req = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ sse_payload.len, sse_payload });
            defer allocator.free(req);
            const resp = try sendRawHttpRequest(allocator, io, port, req);
            defer allocator.free(resp);
            try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
            try testing.expect(std.mem.indexOf(u8, resp, ": keepalive\n\n") != null);
            try testing.expect(std.mem.indexOf(u8, resp, "\"choices\":[],\"usage\":{") != null);
            try testing.expect(std.mem.indexOf(u8, resp, "\"cached_tokens\":") != null);
            try testing.expect(std.mem.indexOf(u8, resp, "\"reasoning_tokens\":") != null);
            try testing.expect(std.mem.indexOf(u8, resp, "data: [DONE]\n\n") != null);
        }

        // 6. `GET /metrics` exposes Prometheus text format with prompt/prefill/cached/GPU metrics!
        {
            const rm = try sendRawHttpRequest(allocator, io, port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-xyz\r\nConnection: close\r\n\r\n");
            defer allocator.free(rm);
            try testing.expect(std.mem.startsWith(u8, rm, "HTTP/1.1 200 OK"));
            try testing.expect(std.mem.indexOf(u8, rm, "text/plain; version=0.0.4") != null);
            const mbody = try httpBodySlice(rm);
            try testing.expect(std.mem.indexOf(u8, mbody, "refract_prompt_tokens_total{model=\"refract-hardened\"}") != null);
            try testing.expect(std.mem.indexOf(u8, mbody, "refract_prefill_tokens_total{model=\"refract-hardened\"}") != null);
            try testing.expect(std.mem.indexOf(u8, mbody, "refract_gpu_driver_allocated_bytes{model=\"refract-hardened\"}") != null);
            try testing.expect(std.mem.indexOf(u8, mbody, "refract_sse_keepalives_total{model=\"refract-hardened\"}") != null);
        }

        srv.stop();
    }

    // Part B: Loopback exemption when `strict == false` AND `503 Service Unavailable` + `Retry-After: 1`
    //         when bounded queue (`max_queued_requests = 0`) is saturated!
    {
        var srv = try serve.RefractServer.init(allocator, io, &device, &kernels, &weights, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "refract-bp",
            .max_concurrency = 1,
            .max_queued_requests = 0, // immediate 503 backpressure test!
            .max_context_tokens = 512,
            .kv_precision = .f32,
            .auth = .{
                .api_key = "ignored-on-loopback",
                .strict = false,
            },
        });
        defer srv.deinit();
        try srv.startBackground();
        const port = srv.boundPort();

        // Loopback exempt without Authorization header when `strict == false`.
        const rmodels = try sendRawHttpRequest(allocator, io, port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(rmodels);
        try testing.expect(std.mem.startsWith(u8, rmodels, "HTTP/1.1 200 OK"));

        // Saturated queue returns 503 + Retry-After: 1 + structured OpenAI error JSON!
        const payload = "{\"messages\":[{\"role\":\"user\",\"content\":\"trigger 503\"}],\"max_tokens\":4}";
        const req = try std.fmt.allocPrint(allocator, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ payload.len, payload });
        defer allocator.free(req);
        const r503 = try sendRawHttpRequest(allocator, io, port, req);
        defer allocator.free(r503);
        try testing.expect(std.mem.startsWith(u8, r503, "HTTP/1.1 503"));
        try testing.expect(std.mem.indexOf(u8, r503, "retry-after: 1") != null or std.mem.indexOf(u8, r503, "Retry-After: 1") != null);
        try testing.expect(std.mem.indexOf(u8, r503, "server_overloaded") != null);

        srv.stop();
    }
}

test "SERVE-HARDEN-6: CLI flags for hardened refract serve and refract chat" {
    const cmd = try cli.parseArgs(&.{
        "serve",
        "--model",
        "m.rfrt",
        "--tokenizer",
        "tok.json",
        "--chat-template",
        "chat.jinja",
        "--api-key",
        "k123",
        "--api-key-strict",
        "--timeout",
        "120",
        "--metrics",
    });
    switch (cmd) {
        .serve => |o| {
            try testing.expectEqualStrings("chat.jinja", o.chat_template_path.?);
            try testing.expectEqualStrings("k123", o.api_key.?);
            try testing.expect(o.api_key_strict);
            try testing.expectEqual(@as(u64, 120), o.timeout_secs);
            try testing.expect(o.enable_metrics);
        },
        else => return error.UnexpectedCommand,
    }

    const chat_cmd = try cli.parseArgs(&.{
        "chat",
        "--model",
        "m.rfrt",
        "--chat-template",
        "chat.jinja",
    });
    switch (chat_cmd) {
        .chat => |o| {
            try testing.expectEqualStrings("chat.jinja", o.chat_template_path.?);
        },
        else => return error.UnexpectedCommand,
    }

    // Conflicting API key flags rejected at CLI parse time.
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{
        "serve",
        "--model",
        "m.rfrt",
        "--api-key",
        "a",
        "--api-key-env",
        "MY_KEY",
    }));
}

fn buildSpecialTagsBpeJson(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (0..256) |b| {
        if (b > 0) try out.append(allocator, ',');
        var utf8_buf: [4]u8 = undefined;
        const piece = model.bpe_tokenizer.byteToUtf8(@intCast(b), &utf8_buf);
        try serve.template.appendJsonQuotedString(&out, allocator, piece);
        var id_buf: [16]u8 = undefined;
        const id_s = std.fmt.bufPrint(&id_buf, ":{d}", .{b}) catch unreachable;
        try out.appendSlice(allocator, id_s);
    }
    try out.appendSlice(
        allocator,
        "},\"merges\":[]},\"added_tokens\":[" ++
            "{\"id\":256,\"content\":\"<|im_start|>\",\"special\":true}," ++
            "{\"id\":257,\"content\":\"<|im_end|>\",\"special\":true}," ++
            "{\"id\":258,\"content\":\"<think>\",\"special\":true}," ++
            "{\"id\":259,\"content\":\"</think>\",\"special\":true}," ++
            "{\"id\":260,\"content\":\"<|channel>thought\",\"special\":true}," ++
            "{\"id\":261,\"content\":\"<channel|>\",\"special\":true}," ++
            "{\"id\":262,\"content\":\"<tool_call>\",\"special\":true}," ++
            "{\"id\":263,\"content\":\"</tool_call>\",\"special\":true}" ++
            "]}",
    );
    return out.toOwnedSlice(allocator);
}

test "SERVE-HARDEN-7: Audit regressions (mid-key force_close, partial <think> lock, special think/tool tags, Gemma prompt_opened_think, additionalProperties/non-object tool schema, mutually exclusive 401/503 metrics, divider guard)" {
    const allocator = testing.allocator;

    // 1. Mid-key `force_close` with multi-byte tokens does NOT reject the in-progress optional key or disable masking.
    {
        const pieces = [_][]const u8{
            "{\"", // 0
            "o", // 1
            "pt_key\":", // 2
            "\":", // 3
            "\"ok\"", // 4
            ",\"req\":", // 5
            "42", // 6
            "}", // 7
            "BAD", // 8
            "<eos>", // 9
        };
        var tbl_tok = try model.Tokenizer.tableTokenizer(allocator, &pieces, .{ .eos_id = 9 });
        defer tbl_tok.deinit();
        var vt = try serve.VocabByteTable.init(allocator, &tbl_tok);
        defer vt.deinit();

        // 1a. `additionalProperties: false` with optional `opt_key` and required `req`:
        //     `force_close` flips mid-way through `"o"` -> must still allow multi-byte `pt_key":` and mask `BAD`!
        const schema_strict =
            \\{"type":"object","properties":{"opt_key":{"type":"string"},"req":{"type":"integer"}},"required":["req"],"additionalProperties":false}
        ;
        var mask_s = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .json_schema, .{
            .root_schema_json = schema_strict,
        }, 11);
        defer mask_s.deinit();

        mask_s.advanceToken(0); // `{"`
        mask_s.advanceToken(1); // `o` (mid-key when `force_close` becomes true!)

        var logits_s = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
        mask_s.applyMask(&logits_s);
        try testing.expect(std.math.isFinite(logits_s[2])); // `pt_key":` allowed
        try testing.expect(!std.math.isFinite(logits_s[8])); // `BAD` masked to -inf

        // 1b. `additionalProperties: true`: mid-key `"o"` under `force_close` closes key cleanly with `":` and masks `BAD`!
        const schema_open =
            \\{"type":"object","properties":{"opt_key":{"type":"string"},"req":{"type":"integer"}},"required":["req"],"additionalProperties":true}
        ;
        var mask_o = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .json_schema, .{
            .root_schema_json = schema_open,
        }, 11);
        defer mask_o.deinit();

        mask_o.advanceToken(0); // `{"`
        mask_o.advanceToken(1); // `o`

        var logits_o = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
        mask_o.applyMask(&logits_o);
        try testing.expect(std.math.isFinite(logits_o[3])); // `":` closes additional key `"o"` cleanly
        try testing.expect(!std.math.isFinite(logits_o[8])); // `BAD` masked to -inf
    }

    // 2. Partial `<think>` prefix (`"<th"`) under `allow_think_prefix = true` MUST lock out `'{'` until opener finishes.
    {
        const pieces = [_][]const u8{
            "<th", // 0
            "ink>", // 1
            "plan", // 2
            "</think>", // 3
            "{", // 4
            "\"a\":1}", // 5
            "<eos>", // 6
        };
        var tbl_tok = try model.Tokenizer.tableTokenizer(allocator, &pieces, .{ .eos_id = 6 });
        defer tbl_tok.deinit();
        var vt = try serve.VocabByteTable.init(allocator, &tbl_tok);
        defer vt.deinit();

        var mask = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .json_object, .{
            .allow_think_prefix = true,
        }, 32);
        defer mask.deinit();

        // Step 1: both `"<th"` and `"{"` are allowed before divergence.
        var l1 = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
        mask.applyMask(&l1);
        try testing.expect(std.math.isFinite(l1[0]));
        try testing.expect(std.math.isFinite(l1[4]));

        // Sample `"<th"` -> now diverged from JSON! `"{"` MUST be masked to -inf; `"ink>"` MUST be finite!
        mask.advanceToken(0);
        var l2 = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
        mask.applyMask(&l2);
        try testing.expect(std.math.isFinite(l2[1]));
        try testing.expect(!std.math.isFinite(l2[4]));
        try testing.expect(!std.math.isFinite(l2[2]));

        // Finish `<think>` -> unconstrained; then `</think>` -> back to JSON object masking!
        mask.advanceToken(1);
        try testing.expect(mask.isInThinkBlock());
        mask.advanceToken(2);
        mask.advanceToken(3);
        try testing.expect(!mask.isInThinkBlock());
        var l3 = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
        mask.applyMask(&l3);
        try testing.expect(std.math.isFinite(l3[4]));
        try testing.expect(!std.math.isFinite(l3[2]));
    }

    // 3. Special-marked (`special: true`) `<think>`, `</think>`, `<channel|>`, `<tool_call>`, `</tool_call>` tokens
    //    MUST advance state in `ConstrainedJsonMask` and be allowed in `applyMask`!
    {
        const bpe_json = try buildSpecialTagsBpeJson(allocator);
        defer allocator.free(bpe_json);
        var bpe_tok = try model.Tokenizer.bpeFromJsonBytes(allocator, bpe_json);
        defer bpe_tok.deinit();

        const think_open_id = bpe_tok.lookupTokenId("<think>").?;
        const think_close_id = bpe_tok.lookupTokenId("</think>").?;
        const gemma_close_id = bpe_tok.lookupTokenId("<channel|>").?;
        const tool_open_id = bpe_tok.lookupTokenId("<tool_call>").?;
        const tool_close_id = bpe_tok.lookupTokenId("</tool_call>").?;
        try testing.expect(bpe_tok.isSpecialId(think_close_id));
        try testing.expect(bpe_tok.isSpecialId(gemma_close_id));
        try testing.expect(bpe_tok.isSpecialId(tool_open_id));
        try testing.expect(bpe_tok.isSpecialId(tool_close_id));

        var vt = try serve.VocabByteTable.init(allocator, &bpe_tok);
        defer vt.deinit();

        // 3a. Special `</think>` and `<channel|>` exit `.in_think` cleanly!
        var m_think = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .json_object, .{
            .prompt_opened_think = true,
        }, 64);
        defer m_think.deinit();
        try testing.expect(m_think.isInThinkBlock());
        m_think.advanceToken(think_close_id);
        try testing.expect(!m_think.isInThinkBlock());

        var m_gemma = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .json_object, .{
            .prompt_opened_think = true,
        }, 64);
        defer m_gemma.deinit();
        try testing.expect(m_gemma.isInThinkBlock());
        m_gemma.advanceToken(gemma_close_id);
        try testing.expect(!m_gemma.isInThinkBlock());

        // 3b. Special `<think>` allowed under `allow_think_prefix = true` and enters `.in_think`.
        var m_open = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .json_object, .{
            .allow_think_prefix = true,
        }, 64);
        defer m_open.deinit();
        const logits = try allocator.alloc(f32, bpe_tok.vocabSize());
        defer allocator.free(logits);
        @memset(logits, 1.0);
        m_open.applyMask(logits);
        try testing.expect(std.math.isFinite(logits[think_open_id]));
        m_open.advanceToken(think_open_id);
        try testing.expect(m_open.isInThinkBlock());

        // 3c. Special `<tool_call>` enters `.literal_open` in `.tool_call_auto` AND is allowed in `.tool_call_required`!
        var m_auto = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .tool_call_auto, .{
            .tools = &.{.{ .name = "calc" }},
        }, 64);
        defer m_auto.deinit();
        m_auto.advanceToken(tool_open_id);
        @memset(logits, 1.0);
        m_auto.applyMask(logits);
        // Now masked to JSON `{"name": ...` — arbitrary letter `'z'` must be -inf!
        const z_id = bpe_tok.lookupTokenId("z").?;
        try testing.expect(!std.math.isFinite(logits[z_id]));

        var m_req = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .tool_call_required, .{
            .tools = &.{.{ .name = "calc" }},
        }, 64);
        defer m_req.deinit();
        @memset(logits, 1.0);
        m_req.applyMask(logits);
        try testing.expect(std.math.isFinite(logits[tool_open_id]));
    }

    // 4. Gemma `prompt_opened_think == true` + `<channel|>` closer (including split across chunk boundary) in `StreamParser`.
    {
        var p = try serve.StreamParser.initWithOptions(allocator, .{
            .prompt_opened_think = true,
            .parse_reasoning = true,
            .parse_tool_calls = true,
            .declared_tools = &.{"calc"},
        });
        defer p.deinit();

        const parts = [_][]const u8{
            "gemma thought ",
            "step<chan",
            "nel|>Visible answer ",
            "<tool_call>{\"name\":\"calc\",\"arguments\":{\"x\":1}}</tool_call>",
        };
        var reasoning: std.ArrayList(u8) = .empty;
        defer reasoning.deinit(allocator);
        var content: std.ArrayList(u8) = .empty;
        defer content.deinit(allocator);
        var calls: std.ArrayList(serve.ParsedToolCall) = .empty;
        defer {
            for (calls.items) |*tc| tc.deinit(allocator);
            calls.deinit(allocator);
        }
        for (parts) |ch| {
            var d = try p.pushTokenBytes(ch);
            defer d.deinit(allocator);
            try reasoning.appendSlice(allocator, d.reasoning_content);
            try content.appendSlice(allocator, d.content);
            for (d.tool_calls) |tc| {
                try calls.append(allocator, .{
                    .id = try allocator.dupe(u8, tc.id),
                    .name = try allocator.dupe(u8, tc.name),
                    .arguments = try allocator.dupe(u8, tc.arguments),
                });
            }
        }
        var fin = try p.finish();
        defer fin.deinit(allocator);
        try reasoning.appendSlice(allocator, fin.reasoning_content);
        try content.appendSlice(allocator, fin.content);

        try testing.expectEqualStrings("gemma thought step", reasoning.items);
        try testing.expectEqualStrings("Visible answer ", content.items);
        try testing.expectEqual(@as(usize, 1), calls.items.len);
        try testing.expectEqualStrings("calc", calls.items[0].name);
    }

    // 5. `additionalProperties`-only schema infers `OBJECT_ONLY`, non-object tool `parameters_json`
    //    never deadlocks at root number/enum, and unsafe schema keys containing `"`/`\` are skipped safely.
    {
        const btok = model.Tokenizer.byteTokenizer();
        var vt = try serve.VocabByteTable.init(allocator, &btok);
        defer vt.deinit();

        // 5a. `additionalProperties` without `type` infers `OBJECT_ONLY`.
        var cs = try serve.CompiledSchema.compileJson(allocator, "{\"additionalProperties\":{\"type\":\"integer\"}}");
        defer cs.deinit();
        try testing.expect(cs.node(cs.root_id).types.object);
        try testing.expect(!cs.node(cs.root_id).types.integer);
        try testing.expect(!cs.node(cs.root_id).types.string);

        // 5b. Non-object tool `parameters_json` (`{"type":"integer"}`) still constrains tool arguments to valid JSON object!
        var m_tool = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .tool_call_required, .{
            .tools = &.{.{ .name = "ping", .parameters_json = "{\"type\":\"integer\"}" }},
        }, 96);
        defer m_tool.deinit();
        const gen = try simulateConstrainedDecode(allocator, &btok, &m_tool, 96, 17);
        defer allocator.free(gen);
        var tp = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"ping"},
        });
        defer tp.deinit();
        var d1 = try tp.pushBytes(gen);
        defer d1.deinit(allocator);
        var d2 = try tp.finish();
        defer d2.deinit(allocator);
        const calls = if (d1.tool_calls.len > 0) d1.tool_calls else d2.tool_calls;
        try testing.expectEqual(@as(usize, 1), calls.len);
        var parsed_args = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed_args.deinit();
        try testing.expect(parsed_args.value == .object);

        // 5c. Unsafe property name (`bad"key`) skipped safely without deadlocking.
        var m_unsafe = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vt, .json_schema, .{
            .root_schema_json = "{\"type\":\"object\",\"properties\":{\"bad\\\"key\":{\"type\":\"integer\"},\"ok\":{\"type\":\"integer\"}},\"required\":[\"bad\\\"key\",\"ok\"],\"additionalProperties\":false}",
        }, 64);
        defer m_unsafe.deinit();
        const gen_u = try simulateConstrainedDecode(allocator, &btok, &m_unsafe, 64, 5);
        defer allocator.free(gen_u);
        var pu = try std.json.parseFromSlice(std.json.Value, allocator, gen_u, .{});
        defer pu.deinit();
        try testing.expect(pu.value.object.get("ok").? == .integer);
    }

    // 6. `refract_requests_total` status labels are mutually exclusive (401 and 503 are NOT double-counted in 4xx/5xx).
    {
        var reg = serve.MetricsRegistry.init(true);
        reg.recordHttpStatus(200);
        reg.recordHttpStatus(400);
        reg.recordHttpStatus(401);
        reg.recordHttpStatus(500);
        reg.recordHttpStatus(503);
        const prom = try reg.renderPrometheus(allocator, "m", .{});
        defer allocator.free(prom);
        try testing.expect(std.mem.indexOf(u8, prom, "refract_requests_total{model=\"m\",status=\"2xx\"} 1\n") != null);
        try testing.expect(std.mem.indexOf(u8, prom, "refract_requests_total{model=\"m\",status=\"4xx\"} 1\n") != null);
        try testing.expect(std.mem.indexOf(u8, prom, "refract_requests_total{model=\"m\",status=\"401\"} 1\n") != null);
        try testing.expect(std.mem.indexOf(u8, prom, "refract_requests_total{model=\"m\",status=\"503\"} 1\n") != null);
        try testing.expect(std.mem.indexOf(u8, prom, "refract_requests_total{model=\"m\",status=\"5xx\"} 1\n") != null);
    }

    // 7. Markdown/code punctuation dividers (`----`, `====`, `|---|---|`) do NOT false-positive repetition guard!
    {
        const dashes: [120]u8 = @splat('-');
        const eqs: [120]u8 = @splat('=');
        var table_div: [120]u8 = undefined;
        for (0..30) |i| @memcpy(table_div[i * 4 .. i * 4 + 4], "|---");
        try testing.expect(!serve.tool_parser.detectCyclicRepetition(&dashes));
        try testing.expect(!serve.tool_parser.detectCyclicRepetition(&eqs));
        try testing.expect(!serve.tool_parser.detectCyclicRepetition(&table_div));
    }
}

fn buildRichBenchmarkBpeJson(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (0..256) |b| {
        if (b > 0) try out.append(allocator, ',');
        var utf8_buf: [4]u8 = undefined;
        const piece = model.bpe_tokenizer.byteToUtf8(@intCast(b), &utf8_buf);
        try serve.template.appendJsonQuotedString(&out, allocator, piece);
        var id_buf: [16]u8 = undefined;
        const id_s = std.fmt.bufPrint(&id_buf, ":{d}", .{b}) catch unreachable;
        try out.appendSlice(allocator, id_s);
    }

    // Build realistic multi-step BPE merge chains for common English/code tokens so the BPE merge loop
    // does real multi-pass work on uncached words.
    const extra_pieces = [_][]const u8{
        "th",    "the",    "in",     "ing",   "er",     "re",      "on",       "an",     "en",    "at",
        "es",    "ed",     "or",     "ti",    "te",     "al",      "ar",       "st",     "to",    "nt",
        "fu",    "fun",    "func",   "funct", "functi", "functio", "function", "re",     "ret",   "retu",
        "retur", "return", "co",     "con",   "cons",   "const",   "va",       "val",    "valu",  "value",
        "pr",    "pro",    "prom",   "promp", "prompt", "ca",      "cac",      "cach",   "cache", "to",
        "tok",   "toke",   "token",  "en",    "enc",    "enco",    "encod",    "encode", "se",    "ser",
        "serv",  "serve",  "server", "co",    "cod",    "code",
    };

    var seen = std.StringHashMap(u32).init(allocator);
    defer seen.deinit();
    for (0..256) |b| {
        var utf8_buf: [4]u8 = undefined;
        const piece = model.bpe_tokenizer.byteToUtf8(@intCast(b), &utf8_buf);
        try seen.put(try allocator.dupe(u8, piece), @intCast(b));
    }
    defer {
        var kit = seen.keyIterator();
        while (kit.next()) |kp| allocator.free(kp.*);
    }

    var next_id: u32 = 256;
    for (extra_pieces) |p| {
        if (seen.contains(p)) continue;
        try out.append(allocator, ',');
        try serve.template.appendJsonQuotedString(&out, allocator, p);
        var id_buf: [16]u8 = undefined;
        const id_s = std.fmt.bufPrint(&id_buf, ":{d}", .{next_id}) catch unreachable;
        try out.appendSlice(allocator, id_s);
        try seen.put(try allocator.dupe(u8, p), next_id);
        next_id += 1;
    }

    const merges = [_][]const u8{
        "t h",     "th e",     "i n",       "in g",  "e r",    "r e",
        "o n",     "a n",      "e n",       "a t",   "e s",    "e d",
        "o r",     "t i",      "t e",       "a l",   "a r",    "s t",
        "t o",     "n t",      "f u",       "fu n",  "fun c",  "func t",
        "funct i", "functi o", "functio n", "re t",  "ret u",  "retu r",
        "retur n", "c o",      "co n",      "con s", "cons t", "v a",
        "va l",    "val u",    "valu e",    "p r",   "pr o",   "pro m",
        "prom p",  "promp t",  "c a",       "ca c",  "cac h",  "cach e",
        "to k",    "tok e",    "toke n",    "en c",  "enc o",  "enco d",
        "encod e", "s e",      "se r",      "ser v", "serv e", "serve r",
        "co d",    "cod e",
    };

    try out.appendSlice(allocator, "},\"merges\":[");
    for (merges, 0..) |m, idx| {
        if (idx > 0) try out.append(allocator, ',');
        try serve.template.appendJsonQuotedString(&out, allocator, m);
    }

    // Add 48 added tokens across multiple first bytes (`<`, `[`, `{`, `@`) including prefix ties.
    try out.appendSlice(allocator, "]},\"added_tokens\":[");
    const added_list = [_][]const u8{
        "<|im_start|>",
        "<|im_start|>system",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|python_tag|>",
        "<|eom_id|>",
        "[TOOL_CALLS]",
        "[INST]",
        "[/INST]",
        "[BOS]",
        "[EOS]",
        "@control_a@",
        "@control_ab@",
        "{|special_0|}",
    };
    for (added_list, 0..) |at, i| {
        if (i > 0) try out.append(allocator, ',');
        var abuf: [96]u8 = undefined;
        const head = std.fmt.bufPrint(&abuf, "{{\"id\":{d},\"content\":", .{next_id}) catch unreachable;
        try out.appendSlice(allocator, head);
        try serve.template.appendJsonQuotedString(&out, allocator, at);
        try out.appendSlice(allocator, ",\"special\":true}");
        next_id += 1;
    }
    // Add 32 more `<|reserved_N|>` added tokens in the `<` bucket to exercise bucket dispatch.
    for (0..32) |r| {
        try out.append(allocator, ',');
        var rbuf: [96]u8 = undefined;
        const entry = std.fmt.bufPrint(
            &rbuf,
            "{{\"id\":{d},\"content\":\"<|reserved_special_{d}|>\",\"special\":true}}",
            .{ next_id, r },
        ) catch unreachable;
        try out.appendSlice(allocator, entry);
        next_id += 1;
    }

    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

test "K3-1: BPE per-call word cache + 256-bucket added-token dispatch bit-exact parity & 64K speedup" {
    const allocator = testing.allocator;
    const json_bytes = try buildRichBenchmarkBpeJson(allocator);
    defer allocator.free(json_bytes);

    var bpe = try model.bpe_tokenizer.BpeTokenizer.initFromJsonBytes(allocator, json_bytes);
    defer bpe.deinit();

    // 1. Verify longest-match priority within first-byte buckets (`<|im_start|>system` beats `<|im_start|>`,
    //    `@control_ab@` beats `@control_a@`) and fast lookupTokenId.
    const im_start_id = bpe.lookupTokenId("<|im_start|>").?;
    const im_start_sys_id = bpe.lookupTokenId("<|im_start|>system").?;
    const ctrl_ab_id = bpe.lookupTokenId("@control_ab@").?;
    const ctrl_a_id = bpe.lookupTokenId("@control_a@").?;
    const sample_special = "<|im_start|>system hello <|im_start|> @control_ab@ @control_a@ [TOOL_CALLS] function return";
    const s_cached = try bpe.encode(allocator, sample_special);
    defer allocator.free(s_cached);
    const s_uncached = try bpe.encodeUncached(allocator, sample_special);
    defer allocator.free(s_uncached);
    try testing.expectEqualSlices(u32, s_uncached, s_cached);
    try testing.expectEqual(im_start_sys_id, s_cached[0]);
    try testing.expect(std.mem.indexOfScalar(u32, s_cached, im_start_id) != null);
    try testing.expect(std.mem.indexOfScalar(u32, s_cached, ctrl_ab_id) != null);
    try testing.expect(std.mem.indexOfScalar(u32, s_cached, ctrl_a_id) != null);

    // 2. Build a ~64K-byte realistic code + chat prompt with repeated words and special tags.
    const unit =
        "<|im_start|>user\nconst value = function(prompt, cache, token, encode, server, code) { return value; };\n" ++
        "the function in the server will encode the prompt token value into the cache and return code.\n<|im_end|>\n";
    var big_prompt: std.ArrayList(u8) = .empty;
    defer big_prompt.deinit(allocator);
    while (big_prompt.items.len < 65_536) {
        try big_prompt.appendSlice(allocator, unit);
    }

    var ts0: std.c.timespec = undefined;
    var ts1: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.UPTIME_RAW, &ts0);
    const ids_uncached = try bpe.encodeUncached(allocator, big_prompt.items);
    defer allocator.free(ids_uncached);
    _ = std.c.clock_gettime(.UPTIME_RAW, &ts1);
    const uncached_ns: u64 = (@as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec))) -
        (@as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec)));

    _ = std.c.clock_gettime(.UPTIME_RAW, &ts0);
    const ids_cached = try bpe.encode(allocator, big_prompt.items);
    defer allocator.free(ids_cached);
    _ = std.c.clock_gettime(.UPTIME_RAW, &ts1);
    const cached_ns: u64 = (@as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec))) -
        (@as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec)));

    // Bit-exact parity between cached and uncached encoding!
    try testing.expectEqualSlices(u32, ids_uncached, ids_cached);

    // Also verify `encodeWithSpans` matches `encode` on all-`.template` spans and suppresses specials on `.input`.
    const all_tmpl = [_]model.bpe_tokenizer.PromptSpan{.{ .start = 0, .len = big_prompt.items.len, .origin = .template }};
    const ids_spans = try bpe.encodeWithSpans(allocator, big_prompt.items, &all_tmpl, .{});
    defer allocator.free(ids_spans);
    try testing.expectEqualSlices(u32, ids_uncached, ids_spans);

    // Cached encoding must be strictly faster than uncached on a 64K prompt!
    try testing.expect(cached_ns < uncached_ns);
    const speedup = @as(f64, @floatFromInt(uncached_ns)) / @as(f64, @floatFromInt(@max(cached_ns, 1)));
    std.debug.print(
        "\n[K3-1] 64K BPE encode: uncached={d:.2}ms cached={d:.2}ms speedup={d:.2}x (tokens={d})\n",
        .{
            @as(f64, @floatFromInt(uncached_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(cached_ns)) / 1_000_000.0,
            speedup,
            ids_cached.len,
        },
    );
}

test "K3-4: XML schema boolean/number coercion, tool-result tool_call_id reordering, and tool argument key-order preservation" {
    const allocator = testing.allocator;

    // 1. XML schema-typed coercion in `tool_parser`: Python `True`/`False`, YAML `yes`/`no`,
    //    quoted integers/floats coerced when schema declares `boolean`/`integer`/`number`,
    //    while `string` schema stays string!
    {
        const tool_defs = [_]serve.ToolDefinition{.{
            .name = "configure",
            .parameters_json =
            \\{"type":"object","properties":{"flag_py":{"type":"boolean"},"flag_yaml":{"type":"boolean"},"flag_no":{"type":"boolean"},"count":{"type":"integer"},"ratio":{"type":"number"},"label":{"type":"string"}}}
            ,
        }};
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"configure"},
            .tool_schemas = &tool_defs,
        });
        defer parser.deinit();

        const xml_payload =
            "<tool_call>\n" ++
            "<function=configure>\n" ++
            "<parameter=flag_py>True</parameter>\n" ++
            "<parameter=flag_yaml>yes</parameter>\n" ++
            "<parameter=flag_no>no</parameter>\n" ++
            "<parameter=count>\"42\"</parameter>\n" ++
            "<parameter=ratio>\"3.14\"</parameter>\n" ++
            "<parameter=label>True</parameter>\n" ++
            "</function>\n" ++
            "</tool_call>";

        var d1 = try parser.pushBytes(xml_payload);
        defer d1.deinit(allocator);
        var d2 = try parser.finish();
        defer d2.deinit(allocator);

        const calls = if (d1.tool_calls.len > 0) d1.tool_calls else d2.tool_calls;
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("configure", calls[0].name);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try testing.expectEqual(true, obj.get("flag_py").?.bool);
        try testing.expectEqual(true, obj.get("flag_yaml").?.bool);
        try testing.expectEqual(false, obj.get("flag_no").?.bool);
        try testing.expectEqual(@as(i64, 42), obj.get("count").?.integer);
        try testing.expectApproxEqAbs(@as(f64, 3.14), obj.get("ratio").?.float, 1e-6);
        try testing.expectEqualStrings("True", obj.get("label").?.string);
    }

    // 2. Consecutive out-of-order `role: "tool"` messages reordered by `tool_call_id` to match
    //    preceding assistant `tool_calls` (both Jinja2 and ChatML fallback), without breaking single-tool turns.
    {
        const tool_calls = [_]serve.ToolCall{
            .{ .id = "call_1", .name = "read", .arguments = "{\"z_path\":\"a.zig\",\"a_line\":10,\"m_meta\":{\"y\":true,\"b\":false}}" },
            .{ .id = "call_2", .name = "read", .arguments = "{\"z_path\":\"b.zig\",\"a_line\":20}" },
            .{ .id = "call_3", .name = "read", .arguments = "{\"z_path\":\"c.zig\",\"a_line\":30}" },
        };
        const messages = [_]serve.ChatMessage{
            .{ .role = .user, .content = "Inspect files" },
            .{ .role = .assistant, .content = "", .tool_calls = &tool_calls },
            // Deliberately out of order: call_3, call_1, call_2!
            .{ .role = .tool, .tool_call_id = "call_3", .content = "RESULT_C" },
            .{ .role = .tool, .tool_call_id = "call_1", .content = "RESULT_A" },
            .{ .role = .tool, .tool_call_id = "call_2", .content = "RESULT_B" },
        };

        // 2a. ChatML fallback (`formatChatPrompt`) reorders tool results AND preserves argument key order!
        var chatml = try serve.formatChatPrompt(allocator, &messages, &.{}, .auto, true);
        defer chatml.deinit(allocator);
        const pos_a = std.mem.indexOf(u8, chatml.text, "RESULT_A").?;
        const pos_b = std.mem.indexOf(u8, chatml.text, "RESULT_B").?;
        const pos_c = std.mem.indexOf(u8, chatml.text, "RESULT_C").?;
        try testing.expect(pos_a < pos_b and pos_b < pos_c);

        // Argument key order preserved: `z_path` before `a_line` before `m_meta`, and `y` before `b`!
        const kz = std.mem.indexOf(u8, chatml.text, "\"z_path\"").?;
        const ka = std.mem.indexOf(u8, chatml.text, "\"a_line\"").?;
        const km = std.mem.indexOf(u8, chatml.text, "\"m_meta\"").?;
        try testing.expect(kz < ka and ka < km);

        // 2b. Jinja2 `renderChatPrompt` with BOTH `| tojson` and `.items()` preserves exact key order AND reorders tool results!
        const jinja_src =
            \\{%- for m in messages -%}
            \\<|im_start|>{{ m.role }}
            \\{%- if m.tool_calls -%}
            \\{%- for tc in m.tool_calls -%}
            \\<call name="{{ tc.function.name }}" json={{ tc.function.arguments | tojson }} keys="{% for k, v in tc.function.arguments.items() %}{{ k }},{% endfor %}"/>
            \\{%- endfor -%}
            \\{%- else -%}
            \\{{ m.content }}
            \\{%- endif -%}<|im_end|>
            \\{%- endfor -%}
        ;
        var tmpl = try serve.ChatTemplate.compileSource(allocator, jinja_src, null, "<|im_end|>");
        defer tmpl.deinit();

        var rendered = try serve.renderChatPrompt(allocator, &messages, &.{}, .auto, .{ .chat_template = &tmpl });
        defer rendered.deinit(allocator);
        const ja = std.mem.indexOf(u8, rendered.text, "RESULT_A").?;
        const jb = std.mem.indexOf(u8, rendered.text, "RESULT_B").?;
        const jc = std.mem.indexOf(u8, rendered.text, "RESULT_C").?;
        try testing.expect(ja < jb and jb < jc);
        try testing.expect(std.mem.indexOf(u8, rendered.text, "keys=\"z_path,a_line,m_meta,\"") != null);
        const jz = std.mem.indexOf(u8, rendered.text, "\"z_path\": \"a.zig\", \"a_line\": 10, \"m_meta\": {\"y\": true, \"b\": false}");
        try testing.expect(jz != null);

        // 2c. Single-tool turn stays completely untouched.
        const single_tc = [_]serve.ToolCall{.{ .id = "only_1", .name = "ping", .arguments = "{}" }};
        const single_msgs = [_]serve.ChatMessage{
            .{ .role = .user, .content = "ping" },
            .{ .role = .assistant, .tool_calls = &single_tc },
            .{ .role = .tool, .tool_call_id = "only_1", .content = "pong" },
        };
        const norm_single = try serve.template.normalizeToolResultOrder(allocator, &single_msgs);
        defer allocator.free(norm_single);
        try testing.expectEqualStrings("pong", norm_single[2].content);
    }
}

test "K3-5a: Suffix warm-cursor +16 ranking bonus, shadow-view diff/JSON indexing, and AdaptiveSpecController" {
    const allocator = testing.allocator;

    // 1. Warm-cursor +16 bonus: Block A has a 4-token match continuing the previous accepted span;
    //    Block B has a longer 6-token match elsewhere. Warm-cursor (+16) gives Block A score 20 > 6!
    {
        var suf = try refract.generation.AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 3,
            .min_draft = 2,
            .max_draft = 6,
            .min_confidence = 0.4,
            .enable_cross_turn = true,
        });
        defer suf.deinit();

        // Corpus: Block A = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        //         Block B = [90, 91, 12, 13, 14, 15, 96, 97, 98, 99] (longer match at [90, 91, 12, 13, 14, 15] -> 96, 97!)
        const corpus = [_]u32{
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            50, 51, 52, 90, 91, 12, 13, 14, 15, 96,
            97, 98, 99, 60, 61, 62,
        };
        try suf.appendTokens(&corpus);

        // First query ends with [10, 11, 12] -> uniquely matches Block A at index 2 (continuation: 13, 14, 15, 16...).
        try suf.appendTokens(&.{ 10, 11, 12 });
        const p1 = suf.propose(4);
        try testing.expect(p1.shouldUse());
        try testing.expectEqual(@as(u32, 13), p1.tokens[0]);
        try testing.expectEqual(@as(u32, 14), p1.tokens[1]);
        try testing.expectEqual(@as(u32, 15), p1.tokens[2]);

        // Accept 3 tokens (13, 14, 15) from Block A -> warm_cursor_pos = 2 + 3 = 5 (end of 15 in Block A).
        suf.recordOutcome(p1.len, 3);
        try suf.appendTokens(&.{ 13, 14, 15 });

        // Now tail ends with [12, 13, 14, 15]. Both Block A (idx 5 -> 16, 17) and Block B (idx 18 -> 96, 97)
        // match [12, 13, 14, 15]; even though Block B is MORE RECENT, Block A gets the +16 warm-cursor bonus!
        const p2 = suf.propose(4);
        try testing.expect(p2.shouldUse());
        try testing.expect(p2.warm_cursor_hit);
        try testing.expectEqual(@as(u32, 16), p2.tokens[0]);
        try testing.expectEqual(@as(u32, 17), p2.tokens[1]);
    }

    // 2. Shadow-view indexing (`indexShadowDiffLines` & `indexShadowJsonEscaped`):
    //    Raw source lines in prompt match `+`-prefixed unified diff lines AND JSON-escaped payloads!
    {
        const tok = model.Tokenizer.byteTokenizer();
        var suf = try refract.generation.AdaptiveSuffixDrafter.init(allocator, .{
            .min_match = 4,
            .min_draft = 2,
            .max_draft = 12,
            .min_confidence = 0.4,
            .enable_cross_turn = true,
        });
        defer suf.deinit();

        const raw_code = "const x = \"hello\";\nreturn x;\n";
        try suf.indexShadowDiffLines(&tok, raw_code);
        try suf.indexShadowJsonEscaped(&tok, raw_code);

        // Query with a `+`-prefixed unified-diff prefix (`+const x`) -> drafts ` = "hello";\n`!
        const diff_query = try tok.encode(allocator, "+const x");
        defer allocator.free(diff_query);
        try suf.appendTokens(diff_query);
        const p_diff = suf.propose(12);
        try testing.expect(p_diff.shouldUse());
        const diff_draft = try tok.decode(allocator, p_diff.slice());
        defer allocator.free(diff_draft);
        try testing.expect(std.mem.startsWith(u8, diff_draft, " = \"hello\""));

        // Start a fresh turn and query with JSON-escaped prefix (`const x = \"`) -> drafts `hello\";\n`!
        try suf.startNewTurn();
        const json_query = try tok.encode(allocator, "const x = \\\"");
        defer allocator.free(json_query);
        try suf.appendTokens(json_query);
        const p_json = suf.propose(12);
        try testing.expect(p_json.shouldUse());
        const json_draft = try tok.decode(allocator, p_json.slice());
        defer allocator.free(json_draft);
        try testing.expect(std.mem.startsWith(u8, json_draft, "hello\\\""));
    }

    // 3. `AdaptiveSpecController`: scales down and enters cooldown on low-acceptance non-suffix streaks,
    //    ALWAYS lets `>= 4`-token suffix hits bypass cooldown, and recovers on high acceptance!
    {
        var ctrl = serve.q38p_backend.AdaptiveSpecController.init(6);
        try testing.expectEqual(@as(usize, 6), ctrl.recommendNonSuffixDraftK(6));

        // Feed repeated 0-acceptance non-suffix steps until EMA drops below threshold and triggers cooldown.
        for (0..5) |_| {
            ctrl.recordStep(4, 0, false);
        }
        try testing.expect(ctrl.cooldown_steps_remaining > 0);
        // Strong suffix hits (`>= 4` tokens) ALWAYS bypass cooldown!
        try testing.expect(ctrl.allowSuffixProposal(4));
        try testing.expect(ctrl.allowSuffixProposal(8));
        try testing.expect(!ctrl.allowSuffixProposal(2));
        // Non-suffix drafting is skipped during cooldown (`returns 0`).
        try testing.expectEqual(@as(usize, 0), ctrl.recommendNonSuffixDraftK(6));

        // High-acceptance step immediately clears cooldown and restores drafting!
        ctrl.recordStep(4, 4, true);
        ctrl.recordStep(4, 4, true);
        ctrl.recordStep(4, 4, true);
        try testing.expectEqual(@as(usize, 0), ctrl.cooldown_steps_remaining);
        try testing.expect(ctrl.recommendNonSuffixDraftK(6) >= 3);
    }
}

test "SERVE-HARDEN-6: Strip post-</think> and post-<channel|> leading newlines without touching plain responses or internal newlines (chunked + 1-byte streaming)" {
    const allocator = testing.allocator;

    const ParseResult = struct {
        content: []u8,
        reasoning: []u8,
        calls: []serve.ParsedToolCall,

        fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
            alloc.free(self.content);
            alloc.free(self.reasoning);
            for (self.calls) |*tc| tc.deinit(alloc);
            alloc.free(self.calls);
        }
    };

    const runStream = struct {
        fn call(
            alloc: std.mem.Allocator,
            opts: serve.StreamParserOptions,
            input: []const u8,
            byte_by_byte: bool,
        ) !ParseResult {
            var parser = try serve.StreamParser.initWithOptions(alloc, opts);
            defer parser.deinit();

            var content: std.ArrayList(u8) = .empty;
            errdefer content.deinit(alloc);
            var reasoning: std.ArrayList(u8) = .empty;
            errdefer reasoning.deinit(alloc);
            var calls: std.ArrayList(serve.ParsedToolCall) = .empty;
            errdefer {
                for (calls.items) |*tc| tc.deinit(alloc);
                calls.deinit(alloc);
            }

            if (byte_by_byte) {
                for (input) |b| {
                    const one = [1]u8{b};
                    var d = try parser.pushTokenBytes(&one);
                    defer d.deinit(alloc);
                    try content.appendSlice(alloc, d.content);
                    try reasoning.appendSlice(alloc, d.reasoning_content);
                    for (d.tool_calls) |tc| {
                        try calls.append(alloc, .{
                            .id = try alloc.dupe(u8, tc.id),
                            .name = try alloc.dupe(u8, tc.name),
                            .arguments = try alloc.dupe(u8, tc.arguments),
                        });
                    }
                }
            } else {
                var d = try parser.pushTokenBytes(input);
                defer d.deinit(alloc);
                try content.appendSlice(alloc, d.content);
                try reasoning.appendSlice(alloc, d.reasoning_content);
                for (d.tool_calls) |tc| {
                    try calls.append(alloc, .{
                        .id = try alloc.dupe(u8, tc.id),
                        .name = try alloc.dupe(u8, tc.name),
                        .arguments = try alloc.dupe(u8, tc.arguments),
                    });
                }
            }

            var fin = try parser.finish();
            defer fin.deinit(alloc);
            try content.appendSlice(alloc, fin.content);
            try reasoning.appendSlice(alloc, fin.reasoning_content);
            for (fin.tool_calls) |tc| {
                try calls.append(alloc, .{
                    .id = try alloc.dupe(u8, tc.id),
                    .name = try alloc.dupe(u8, tc.name),
                    .arguments = try alloc.dupe(u8, tc.arguments),
                });
            }

            return .{
                .content = try content.toOwnedSlice(alloc),
                .reasoning = try reasoning.toOwnedSlice(alloc),
                .calls = try calls.toOwnedSlice(alloc),
            };
        }
    }.call;

    // 1. `<think>plan</think>\n\n<tool_call>...</tool_call>` -> empty content, reasoning "plan", 1 tool call (chunked + 1-byte).
    const think_tool_xml =
        "<think>plan</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\nfoo.txt\n</parameter>\n</function>\n</tool_call>";
    for ([_]bool{ false, true }) |byte_by_byte| {
        var r = try runStream(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"read"},
            .parse_reasoning = true,
        }, think_tool_xml, byte_by_byte);
        defer r.deinit(allocator);

        try testing.expectEqualStrings("", r.content);
        try testing.expectEqualStrings("plan", r.reasoning);
        try testing.expectEqual(@as(usize, 1), r.calls.len);
        try testing.expectEqualStrings("read", r.calls[0].name);
        var args = try std.json.parseFromSlice(std.json.Value, allocator, r.calls[0].arguments, .{});
        defer args.deinit();
        try testing.expectEqualStrings("foo.txt", args.value.object.get("path").?.string);
    }

    // 1b. Same with `prompt_opened_think = true` (Qwen3.8 template opens `<think>` in prompt).
    const prompt_opened_tool_xml =
        "Let me read.</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\nfoo.txt\n</parameter>\n</function>\n</tool_call>";
    for ([_]bool{ false, true }) |byte_by_byte| {
        var r = try runStream(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"read"},
            .parse_reasoning = true,
            .prompt_opened_think = true,
        }, prompt_opened_tool_xml, byte_by_byte);
        defer r.deinit(allocator);

        try testing.expectEqualStrings("", r.content);
        try testing.expectEqualStrings("Let me read.", r.reasoning);
        try testing.expectEqual(@as(usize, 1), r.calls.len);
        try testing.expectEqualStrings("read", r.calls[0].name);
    }

    // 2. `<think>plan</think>\n\nCEDAR-7426-LANTERN\n\nLine 2` -> leading newlines trimmed, internal `\n\n` preserved!
    const think_text = "<think>plan</think>\r\n\nCEDAR-7426-LANTERN\n\nLine 2";
    for ([_]bool{ false, true }) |byte_by_byte| {
        var r = try runStream(allocator, .{
            .parse_reasoning = true,
        }, think_text, byte_by_byte);
        defer r.deinit(allocator);

        try testing.expectEqualStrings("CEDAR-7426-LANTERN\n\nLine 2", r.content);
        try testing.expectEqualStrings("plan", r.reasoning);
        try testing.expectEqual(@as(usize, 0), r.calls.len);
    }

    // 2b. Gemma `<|channel>thought...<channel|>\n\n...` also trims leading post-thought newlines only.
    const gemma_text = "<|channel>thoughtplan<channel|>\n\nHello\n\nWorld";
    for ([_]bool{ false, true }) |byte_by_byte| {
        var r = try runStream(allocator, .{
            .parse_reasoning = true,
        }, gemma_text, byte_by_byte);
        defer r.deinit(allocator);

        try testing.expectEqualStrings("Hello\n\nWorld", r.content);
        try testing.expectEqualStrings("plan", r.reasoning);
    }

    // 3. Plain non-think `"\n\nHello"` -> leading `\n\n` MUST be preserved untouched!
    for ([_]bool{ false, true }) |byte_by_byte| {
        var r = try runStream(allocator, .{
            .parse_reasoning = true,
            .parse_tool_calls = true,
        }, "\n\nHello", byte_by_byte);
        defer r.deinit(allocator);

        try testing.expectEqualStrings("\n\nHello", r.content);
        try testing.expectEqualStrings("", r.reasoning);
    }

    // 4. Think-only response with trailing `\n\n` (including held-back stop prefix at `finish()`) -> empty content!
    for ([_]bool{ false, true }) |byte_by_byte| {
        var r1 = try runStream(allocator, .{
            .parse_reasoning = true,
        }, "<think>only thinking</think>\n\n", byte_by_byte);
        defer r1.deinit(allocator);
        try testing.expectEqualStrings("", r1.content);
        try testing.expectEqualStrings("only thinking", r1.reasoning);

        // User stop starting with `\n\n` forces `\n\n` to stay in `holdback` until `finish()`.
        var r2 = try runStream(allocator, .{
            .parse_reasoning = true,
            .user_stops = &.{"\n\nSTOP"},
        }, "<think>only thinking</think>\n\n", byte_by_byte);
        defer r2.deinit(allocator);
        try testing.expectEqualStrings("", r2.content);
        try testing.expectEqualStrings("only thinking", r2.reasoning);
    }
}

test "SERVE-OPT-1: 16K Jinja render, SIMD validateJsonDepth, O(N) StreamParser + repetition guard, bitset ConstrainedJsonMask, and 16K CoarsePrefixCache" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Jinja 16K-token (~64 KB) Muse/Qwen-style multi-replace + trim + macro render.
    {
        const tmpl_src =
            "{%- macro esc(v) -%}{{- v | string | replace('<|', '< |') | replace('<image>', '< image>') | replace('<video>', '< video>') -}}{%- endmacro -%}" ++
            "{%- macro render_content(c) -%}{{- esc(c) -}}{%- endmacro -%}" ++
            "{%- for m in messages -%}" ++
            "{{- '<|im_start|>' + m.role + '\\n' + (render_content(m.content) | trim) + '<|im_end|>\\n' -}}" ++
            "{%- endfor -%}" ++
            "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>\n{%- endif -%}";
        var ct = try serve.ChatTemplate.compileSource(allocator, tmpl_src, null, "<|im_end|>");
        defer ct.deinit();

        const big_user = try allocator.alloc(u8, 64 * 1024);
        defer allocator.free(big_user);
        for (big_user, 0..) |*b, idx| {
            b.* = if ((idx % 64) == 63) '\n' else @as(u8, 'a' + @as(u8, @intCast(idx % 26)));
        }
        big_user[0] = ' ';
        big_user[big_user.len - 1] = ' ';

        const msgs = [_]serve.ChatMessage{
            .{ .role = .system, .content = "You are a helpful coding assistant." },
            .{ .role = .user, .content = big_user },
        };

        const t0 = Io.Timestamp.now(io, .awake).nanoseconds;
        const iters: usize = 20;
        for (0..iters) |_| {
            var formatted = try serve.renderChatPrompt(allocator, &msgs, &.{}, .auto, .{
                .chat_template = &ct,
                .add_generation_prompt = true,
            });
            defer formatted.deinit(allocator);
            try testing.expect(formatted.prompt_opened_think);
            try testing.expect(formatted.text.len > 64 * 1024);
            try testing.expect(std.mem.endsWith(u8, formatted.text, "<|im_start|>assistant\n<think>"));
        }
        const elapsed_us: f64 = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t0)) / 1000.0;
        std.debug.print("\n  [SERVE-OPT-1] Jinja 64KB render: {d:.1} us/req\n", .{elapsed_us / @as(f64, @floatFromInt(iters))});
    }

    // 2. SIMD validateJsonDepth correctness across 16-byte chunk boundaries & escaped quotes.
    {
        try testing.expect(serve.server.validateJsonDepth("{\"a\":\"0123456789abcde\\\"{{{{{{{{{{{{{{{{{{{{{\",\"b\":[[[1]]]}", 4));
        try testing.expect(!serve.server.validateJsonDepth("{\"a\":[[[1]]]}", 3));
        try testing.expect(serve.server.validateJsonDepth("{\"a\":\"\\\\\\\\\\\"{{{{{{\"}", 1));
        const big_json = try allocator.alloc(u8, 128 * 1024);
        defer allocator.free(big_json);
        @memset(big_json, 'x');
        big_json[0] = '{';
        big_json[1] = '"';
        big_json[2] = 'p';
        big_json[3] = '"';
        big_json[4] = ':';
        big_json[5] = '"';
        big_json[big_json.len - 2] = '"';
        big_json[big_json.len - 1] = '}';
        const t0 = Io.Timestamp.now(io, .awake).nanoseconds;
        for (0..100) |_| {
            try testing.expect(serve.server.validateJsonDepth(big_json, 4096));
        }
        const elapsed_us: f64 = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t0)) / 1000.0;
        std.debug.print("  [SERVE-OPT-1] SIMD validateJsonDepth 128KB: {d:.1} us/req\n", .{elapsed_us / 100.0});
    }

    // 3. StreamParser O(N) large tool call (XML + Mistral JSON) + normal/think fast paths + repetition detector.
    {
        // 3a. Large 32KB XML tool call streamed in 4-byte tokens (previously O(N^2)).
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"write_file"},
            .parse_reasoning = true,
            .enable_repetition_guard = true,
        });
        defer parser.deinit();

        var xml_payload: std.ArrayList(u8) = .empty;
        defer xml_payload.deinit(allocator);
        try xml_payload.appendSlice(allocator, "<think>");
        for (0..500) |i| {
            var line_buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&line_buf, "step {d} ok; ", .{i}) catch unreachable;
            try xml_payload.appendSlice(allocator, s);
        }
        try xml_payload.appendSlice(allocator, "</think>\n<tool_call>\n<function=write_file>\n<parameter=content>\n");
        for (0..2048) |i| {
            var line_buf: [24]u8 = undefined;
            const s = std.fmt.bufPrint(&line_buf, "line_{d:0>4}=val\n", .{i}) catch unreachable;
            try xml_payload.appendSlice(allocator, s);
        }
        try xml_payload.appendSlice(allocator, "</parameter>\n</function>\n</tool_call>");

        const t0 = Io.Timestamp.now(io, .awake).nanoseconds;
        var calls_found: usize = 0;
        var pos: usize = 0;
        while (pos < xml_payload.items.len) {
            const end = @min(pos + 4, xml_payload.items.len);
            const d = try parser.pushTokenBytesBorrowed(xml_payload.items[pos..end]);
            calls_found += d.tool_calls.len;
            pos = end;
        }
        const fin = try parser.finishBorrowed();
        calls_found += fin.tool_calls.len;
        const elapsed_us: f64 = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t0)) / 1000.0;
        try testing.expectEqual(@as(usize, 1), calls_found);
        try testing.expect(!parser.wasRepetitionStopped());
        std.debug.print("  [SERVE-OPT-1] StreamParser 32KB think+tool_call (4B tokens): {d:.1} us\n", .{elapsed_us});

        // 3a-2. Normal text streaming throughput (10,000 realistic 4B tokens with full 2KB rep window).
        var norm_parser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"write_file"},
            .parse_reasoning = true,
            .enable_repetition_guard = true,
        });
        defer norm_parser.deinit();
        const words = [_][]const u8{
            "The ", "qui", "ck ", "bro", "wn ", "fox ", "jum", "ps ",
            "ove", "r a ", "laz", "y d", "og. ", "Zig ", "and ", "Met",
            "al4 ", "run ", "fas", "t!\n", "App", "le ", "Sil", "ico",
            "n M", "5 M", "ax ", "has ", "hig", "h b", "and", "wid",
        };
        const tn0 = Io.Timestamp.now(io, .awake).nanoseconds;
        var total_emitted: usize = 0;
        var prng = std.Random.DefaultPrng.init(42);
        const rng = prng.random();
        for (0..10_000) |_| {
            const d = try norm_parser.pushTokenBytesBorrowed(words[rng.intRangeLessThan(usize, 0, words.len)]);
            total_emitted += d.content.len;
        }
        const nfin = try norm_parser.finishBorrowed();
        total_emitted += nfin.content.len;
        const norm_us: f64 = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - tn0)) / 1000.0;
        try testing.expect(total_emitted > 30_000);
        std.debug.print("  [SERVE-OPT-1] StreamParser 10K normal tokens: {d:.1} us ({d:.1} ns/tok)\n", .{ norm_us, norm_us * 1000.0 / 10_000.0 });

        // 3b. Mistral JSON incremental balance check across 4-byte chunks.
        var mparser = try serve.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .declared_tools = &.{"search"},
        });
        defer mparser.deinit();
        const mistral_in = "[TOOL_CALLS][{\"name\":\"search\",\"arguments\":{\"q\":\"hello } world \\\"test\\\"\"}}]after";
        var mcalls: usize = 0;
        var mafter: std.ArrayList(u8) = .empty;
        defer mafter.deinit(allocator);
        var mp: usize = 0;
        while (mp < mistral_in.len) {
            const end = @min(mp + 3, mistral_in.len);
            const d = try mparser.pushTokenBytesBorrowed(mistral_in[mp..end]);
            mcalls += d.tool_calls.len;
            try mafter.appendSlice(allocator, d.content);
            mp = end;
        }
        const mfin = try mparser.finishBorrowed();
        mcalls += mfin.tool_calls.len;
        try mafter.appendSlice(allocator, mfin.content);
        try testing.expectEqual(@as(usize, 1), mcalls);
        try testing.expectEqualStrings("after", mafter.items);

        // 3c. Exact repetition detector check: short cycle, long cycle, and non-alphanumeric divider guard.
        var short_rep: [64]u8 = undefined;
        for (0..16) |k| @memcpy(short_rep[k * 4 ..][0..4], "abcd");
        try testing.expect(serve.tool_parser.detectCyclicRepetition(&short_rep));
        const long_unit = "The quick brown fox jumps over the lazy dog 012345678901234567890123456789!";
        const long_rep = long_unit ++ long_unit ++ long_unit;
        try testing.expect(serve.tool_parser.detectCyclicRepetition(long_rep));
        var divider: [80]u8 = undefined;
        @memset(&divider, '-');
        try testing.expect(!serve.tool_parser.detectCyclicRepetition(&divider));
    }

    // 4. CoarsePrefixCache rolling block-hash matching across 16 cached 16K-token prefixes.
    {
        var cache = serve.CoarsePrefixCache.init(allocator, .{
            .max_entries = 16,
            .max_gpu_bytes = 1024 * 1024 * 1024,
        });
        defer cache.deinit();

        const prompt_len: usize = 16384;
        const meta_stride: usize = 16;
        for (0..16) |eidx| {
            const toks = try allocator.alloc(u32, prompt_len);
            for (0..prompt_len) |ti| {
                toks[ti] = @intCast((ti * 31 + 7) % 100000);
            }
            // Diverge each entry at a distinct point between 10240 and 16000.
            const div_pos = 10240 + eidx * 352;
            for (div_pos..prompt_len) |ti| {
                toks[ti] = @intCast(500000 + eidx * 100000 + ti);
            }
            try cache.insert(.{
                .allocator = allocator,
                .prefix_tokens = toks,
                .num_levels = 1,
                .meta_stride = meta_stride,
                .kv_precision = .i8,
                .total_gpu_bytes = 1024,
            });
        }

        const query = try allocator.alloc(u32, prompt_len);
        defer allocator.free(query);
        for (0..prompt_len) |ti| {
            query[ti] = @intCast((ti * 31 + 7) % 100000);
        }
        // Match entry 11 up to 10240 + 11*352 = 14112 tokens, then diverge at 14115.
        for (14112..prompt_len) |ti| {
            query[ti] = @intCast(500000 + 11 * 100000 + ti);
        }
        query[14115] = 9999999;

        const t0 = Io.Timestamp.now(io, .awake).nanoseconds;
        var last_matched: usize = 0;
        for (0..200) |_| {
            const m = cache.matchLongestAligned(query, meta_stride, .i8, false) orelse return error.TestUnexpectedResult;
            last_matched = m.matched_tokens;
        }
        const elapsed_us: f64 = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t0)) / 1000.0;
        try testing.expectEqual(@as(usize, 14112), last_matched);
        std.debug.print("  [SERVE-OPT-1] CoarsePrefixCache 16x16K match: {d:.1} us/lookup\n", .{elapsed_us / 200.0});
    }

    // 5. 30-tool zero-reserialize `ToolDefinition.raw_value` + SIMD `tojson` render parity & speed.
    {
        var req_json: std.ArrayList(u8) = .empty;
        defer req_json.deinit(allocator);
        try req_json.appendSlice(allocator, "{\"tools\":[");
        for (0..30) |ti| {
            if (ti > 0) try req_json.append(allocator, ',');
            var tb: [384]u8 = undefined;
            const entry = std.fmt.bufPrint(
                &tb,
                "{{\"type\":\"function\",\"function\":{{\"name\":\"tool_{d}\",\"description\":\"Execute agentic action number {d} with \\\"quoted\\\" path\\\\name and unicode \\u00e9\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"path\":{{\"type\":\"string\"}},\"limit\":{{\"type\":\"integer\"}}}},\"required\":[\"path\"]}}}}}}",
                .{ ti, ti },
            ) catch unreachable;
            try req_json.appendSlice(allocator, entry);
        }
        try req_json.appendSlice(allocator, "]}");

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, req_json.items, .{});
        defer parsed.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const tools = try serve.server.parseTools(arena.allocator(), parsed.value.object);
        try testing.expectEqual(@as(usize, 30), tools.len);
        try testing.expect(tools[0].raw_value != null);
        try testing.expect(tools[0].parameters_value != null);

        const tool_tmpl =
            "{%- for t in tools -%}{{ t | tojson }}\n{%- endfor -%}" ++
            "{%- for m in messages -%}{{ m.content }}{%- endfor -%}";
        var ct = try serve.ChatTemplate.compileSource(allocator, tool_tmpl, null, null);
        defer ct.deinit();
        const msgs = [_]serve.ChatMessage{.{ .role = .user, .content = "run" }};

        // Parity check: raw_value fast path must match string-only raw_json path byte-for-byte.
        const tools_str_only = try arena.allocator().dupe(serve.ToolDefinition, tools);
        for (tools_str_only) |*t| {
            t.raw_value = null;
            t.parameters_value = null;
        }
        var p_fast = try serve.renderChatPrompt(allocator, &msgs, tools, .auto, .{ .chat_template = &ct });
        defer p_fast.deinit(allocator);
        var p_str = try serve.renderChatPrompt(allocator, &msgs, tools_str_only, .auto, .{ .chat_template = &ct });
        defer p_str.deinit(allocator);
        try testing.expectEqualStrings(p_str.text, p_fast.text);

        const t0 = Io.Timestamp.now(io, .awake).nanoseconds;
        for (0..50) |_| {
            var p = try serve.renderChatPrompt(allocator, &msgs, tools, .auto, .{ .chat_template = &ct });
            p.deinit(allocator);
        }
        const elapsed_us: f64 = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t0)) / 1000.0;
        std.debug.print("  [SERVE-OPT-1] 30-tool zero-reparse + SIMD tojson render: {d:.1} us/req\n", .{elapsed_us / 50.0});
    }
}

test "SERVE-OPT-2: BPE lock-free L1 + 64-shard cache, ASCII LUT, SIMD added scan & fast decode parity" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Always-run synthetic BPE edge-case + multi-thread parity (covers <256B and >=256B L1,
    //    multi-token L1/L2 entries, 2B/short/multi-merge/long>32B BPE, SIMD added scan, and fast decode).
    {
        const json_bytes = try buildRichBenchmarkBpeJson(allocator);
        defer allocator.free(json_bytes);
        var bpe = try model.bpe_tokenizer.BpeTokenizer.initFromJsonBytes(allocator, json_bytes);
        defer bpe.deinit();

        // Repeated multi-token words, 2-byte pairs, repeated same-pair merges ("aaaaaaa"),
        // long >32-byte tokens, contractions, UTF-8, and multiple added-token prefixes (<, @, [).
        var synth: std.ArrayList(u8) = .empty;
        defer synth.deinit(allocator);
        const unit =
            "<|im_start|>user\n" ++
            "aaaaaaaaaa bbbbbbbbbb supercalifragilisticexpialidocious_long_word_over_32_bytes " ++
            "don't WE'VE @control_ab@ [TOOL_CALLS] function return cache token 12345 café 🚀\n" ++
            "<|im_end|>\n";
        for (0..40) |_| try synth.appendSlice(allocator, unit);

        const unc = try bpe.encodeUncached(allocator, synth.items);
        defer allocator.free(unc);
        const enc1 = try bpe.encode(allocator, synth.items);
        defer allocator.free(enc1);
        const enc2 = try bpe.encode(allocator, synth.items);
        defer allocator.free(enc2);
        try testing.expectEqualSlices(u32, unc, enc1);
        try testing.expectEqualSlices(u32, unc, enc2);

        const no_spec = try bpe.encodeNoSpecial(allocator, synth.items);
        defer allocator.free(no_spec);
        const dec_no_spec = try bpe.decodeWithOptions(allocator, no_spec, .{ .skip_special_tokens = false });
        defer allocator.free(dec_no_spec);
        try testing.expectEqualStrings(synth.items, dec_no_spec);

        const dec_full = try bpe.decodeWithOptions(allocator, enc1, .{ .skip_special_tokens = false });
        defer allocator.free(dec_full);
        try testing.expectEqualStrings(synth.items, dec_full);

        // Verify decodeSingleTokenInto matches decodeWithOptions on every token in the vocab.
        var single_buf: std.ArrayList(u8) = .empty;
        defer single_buf.deinit(allocator);
        for (0..bpe.vocabSize()) |tid| {
            const id: u32 = @intCast(tid);
            const single = try bpe.decodeSingleTokenInto(id, allocator, &single_buf);
            const bulk = try bpe.decodeWithOptions(allocator, &.{id}, .{ .skip_special_tokens = false });
            defer allocator.free(bulk);
            try testing.expectEqualStrings(bulk, single);
        }

        // 8-thread concurrent encode parity on synthetic BPE.
        const SynthCtx = struct {
            bpe: *const model.bpe_tokenizer.BpeTokenizer,
            text: []const u8,
            expected: []const u32,
            mismatch: std.atomic.Value(bool) = .init(false),
            fn run(ctx: *@This()) void {
                const a = std.heap.c_allocator;
                for (0..8) |_| {
                    const out = ctx.bpe.encode(a, ctx.text) catch {
                        ctx.mismatch.store(true, .release);
                        return;
                    };
                    defer a.free(out);
                    if (!std.mem.eql(u32, out, ctx.expected)) {
                        ctx.mismatch.store(true, .release);
                    }
                }
            }
        };
        var sctx = SynthCtx{ .bpe = &bpe, .text = synth.items, .expected = unc };
        var threads: [8]std.Thread = undefined;
        for (&threads) |*th| th.* = try std.Thread.spawn(.{}, SynthCtx.run, .{&sctx});
        for (&threads) |th| th.join();
        try testing.expect(!sctx.mismatch.load(.acquire));
    }

    // 2. Real Qwen4/Muse 64KB cold/warm/concurrent parity & speed profile when model tokenizers exist.
    const paths = [_]struct { name: []const u8, path: []const u8 }{
        .{ .name = "Qwen4", .path = "/Users/sebastian/.models/CerebralCoding/Qwen4-35B-A3B-Refract-HINT8/tokenizer.json" },
        .{ .name = "Muse", .path = "/Users/sebastian/.models/CerebralCoding/Muse-Glimmer-1.5-30B-Refract-HINT8/tokenizer.json" },
    };

    // Build a realistic 64KB (~16K tokens) diverse code + JSON + chat prompt using PRNG
    // so there are thousands of distinct words/identifiers/numbers/paths + repeated common words.
    var prompt: std.ArrayList(u8) = .empty;
    defer prompt.deinit(allocator);
    var spans: std.ArrayList(model.bpe_tokenizer.PromptSpan) = .empty;
    defer spans.deinit(allocator);

    const sys_open = "<|im_start|>system\nYou are a helpful coding assistant.\n<|im_end|>\n<|im_start|>user\n";
    try spans.append(allocator, .{ .start = 0, .len = sys_open.len, .origin = .template });
    try prompt.appendSlice(allocator, sys_open);

    const input_start = prompt.items.len;
    var prng = std.Random.DefaultPrng.init(0xC0FFEE42);
    const rng = prng.random();
    const common_words = [_][]const u8{
        "the",      "of",        "to",        "in",        "and",      "for",      "is",      "that",
        "const",    "return",    "fn",        "var",       "if",       "else",     "while",   "struct",
        "allocator", "buffer",   "token",     "cache",     "prefix",   "server",   "request", "response",
        "function", "parameter", "result",    "error",     "value",    "index",    "length",  "offset",
    };
    const prefixes = [_][]const u8{ "compute", "encode", "decode", "parse", "render", "match", "flush", "dispatch", "alloc", "validate", "stream", "format" };
    const suffixes = [_][]const u8{ "Batch", "Chunk", "Span", "Token", "Slot", "Table", "Cache", "Queue", "State", "Mask", "Header", "Frame" };

    var line_idx: usize = 0;
    while (prompt.items.len < 65_536) : (line_idx += 1) {
        var buf: [512]u8 = undefined;
        const w0 = common_words[rng.uintLessThan(usize, common_words.len)];
        const w1 = common_words[rng.uintLessThan(usize, common_words.len)];
        const w2 = common_words[rng.uintLessThan(usize, common_words.len)];
        const pfx = prefixes[line_idx % prefixes.len];
        const sfx = suffixes[(line_idx / prefixes.len) % suffixes.len];
        const line = std.fmt.bufPrint(
            &buf,
            "pub fn {s}{s}_{d}(self: *Engine, {s}: []const u8, {s}_id: u64) !usize {{ // path=/opt/src/{s}_{d}.zig {s} {s} {d}\n    const json = \"{{\\\"id\\\":{d},\\\"name\\\":\\\"{s}_{d}\\\",\\\"score\\\":{d}.{d}}}\";\n    return {s}.len + {d};\n}}\n",
            .{
                pfx, sfx, line_idx, w0, w1, w2, line_idx, w0, w1, line_idx * 17 + 3,
                line_idx, pfx, line_idx % 997, line_idx % 100, (line_idx * 37) % 1000, w2, line_idx,
            },
        ) catch unreachable;
        try prompt.appendSlice(allocator, line);
    }
    // Append tricky edge cases: >32-byte single pre-tokens (long identifier, hex, repeated punct),
    // contractions, combining marks, and multilingual UTF-8 to verify bit-exact parity across all paths.
    try prompt.appendSlice(
        allocator,
        "supercalifragilisticexpialidocious_long_identifier_exceeding_thirty_two_bytes_0123456789abcdef\n" ++
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! don't WE'VE you're cafe\u{0301} 日本語テスト 🚀✨\n",
    );
    try spans.append(allocator, .{ .start = input_start, .len = prompt.items.len - input_start, .origin = .input });
    const close_tag = "<|im_end|>\n<|im_start|>assistant\n";
    try spans.append(allocator, .{ .start = prompt.items.len, .len = close_tag.len, .origin = .template });
    try prompt.appendSlice(allocator, close_tag);

    for (paths) |item| {
        const t_load0 = Io.Timestamp.now(io, .awake).nanoseconds;
        var tok = model.BpeTokenizer.openFile(allocator, std.Io.Dir.cwd(), io, item.path) catch |err| switch (err) {
            error.FileNotFound, error.AccessDenied => {
                std.debug.print("\n  [TOK-BENCH] {s}: skipped ({s})\n", .{ item.name, @errorName(err) });
                continue;
            },
            else => return err,
        };
        defer tok.deinit();
        const load_ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t_load0)) / 1_000_000.0;

        // Cold encodeWithSpans
        const t_cold0 = Io.Timestamp.now(io, .awake).nanoseconds;
        const ids_cold = try tok.encodeWithSpans(allocator, prompt.items, spans.items, .{});
        defer allocator.free(ids_cold);
        const cold_ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t_cold0)) / 1_000_000.0;

        // Warm encodeWithSpans (5 runs)
        const t_warm0 = Io.Timestamp.now(io, .awake).nanoseconds;
        for (0..5) |run_i| {
            const ids = try tok.encodeWithSpans(allocator, prompt.items, spans.items, .{});
            defer allocator.free(ids);
            if (run_i == 0) try testing.expectEqualSlices(u32, ids_cold, ids);
        }
        const warm_ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t_warm0)) / 5_000_000.0;

        // Warm encode (with added_tokens scan across all 64KB)
        const t_enc0 = Io.Timestamp.now(io, .awake).nanoseconds;
        for (0..5) |run_i| {
            const ids = try tok.encode(allocator, prompt.items);
            defer allocator.free(ids);
            if (run_i == 0) try testing.expectEqualSlices(u32, ids_cold, ids);
        }
        const enc_ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t_enc0)) / 5_000_000.0;

        // Uncached encode (bit-exact oracle)
        const t_unc0 = Io.Timestamp.now(io, .awake).nanoseconds;
        const ids_unc = try tok.encodeUncached(allocator, prompt.items);
        defer allocator.free(ids_unc);
        const unc_ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t_unc0)) / 1_000_000.0;
        try testing.expectEqualSlices(u32, ids_unc, ids_cold);

        // Decode 16K+ tokens (bit-exact round-trip check)
        const t_dec0 = Io.Timestamp.now(io, .awake).nanoseconds;
        for (0..5) |run_i| {
            const dec = try tok.decodeWithOptions(allocator, ids_cold, .{ .skip_special_tokens = false });
            defer allocator.free(dec);
            if (run_i == 0) try testing.expectEqualStrings(prompt.items, dec);
        }
        const dec_ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t_dec0)) / 5_000_000.0;

        // 8-thread concurrent warm encodeWithSpans (verifies lock-free L1 scaling & thread safety)
        const WorkerCtx = struct {
            tok: *const model.BpeTokenizer,
            text: []const u8,
            spans: []const model.bpe_tokenizer.PromptSpan,
            expected: []const u32,
            alloc: std.mem.Allocator,
            mismatch: std.atomic.Value(bool) = .init(false),
            fn run(ctx: *@This()) void {
                for (0..4) |_| {
                    const out = ctx.tok.encodeWithSpans(ctx.alloc, ctx.text, ctx.spans, .{}) catch {
                        ctx.mismatch.store(true, .release);
                        return;
                    };
                    defer ctx.alloc.free(out);
                    if (!std.mem.eql(u32, out, ctx.expected)) {
                        ctx.mismatch.store(true, .release);
                    }
                }
            }
        };
        var wctx = WorkerCtx{
            .tok = &tok,
            .text = prompt.items,
            .spans = spans.items,
            .expected = ids_unc,
            .alloc = std.heap.c_allocator,
        };
        const t_conc0 = Io.Timestamp.now(io, .awake).nanoseconds;
        var threads: [8]std.Thread = undefined;
        for (&threads) |*th| th.* = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
        for (&threads) |th| th.join();
        const conc_total_ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t_conc0)) / 1_000_000.0;
        try testing.expect(!wctx.mismatch.load(.acquire));

        std.debug.print(
            "\n  [TOK-BENCH] {s} (vocab={d}, merges={d}, added={d}, cl100k={}, tokens={d}):\n" ++
                "    load={d:.1}ms | cold_spans={d:.2}ms | warm_spans={d:.2}ms | warm_encode={d:.2}ms | uncached={d:.2}ms | decode={d:.2}ms | 8x4_conc={d:.2}ms ({d:.2}ms/req wall)\n",
            .{
                item.name, tok.vocabSize(), tok.mergeCount(), tok.added_tokens.len, tok.pre_tokenizer.cl100k_regex, ids_cold.len,
                load_ms, cold_ms, warm_ms, enc_ms, unc_ms, dec_ms, conc_total_ms, conc_total_ms / 4.0,
            },
        );
    }
}

test "SERVE-BRIDGE-1: Metal 4 bridge driver VRAM reclamation after buffer release and non-timing commit" {
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    const alloc_bytes: usize = 32 * 1024 * 1024;

    // Case A: pure shared + private buffer alloc/free without any command buffer
    {
        const drv0 = device.driverCurrentAllocatedBytes();
        var buf_shared = try device.allocShared(alloc_bytes);
        var buf_priv = try device.allocPrivate(alloc_bytes);
        const drv_mid = device.driverCurrentAllocatedBytes();
        buf_shared.deinit();
        buf_priv.deinit();
        const drv1 = device.driverCurrentAllocatedBytes();
        try testing.expect(drv_mid >= drv0 + alloc_bytes);
        try testing.expect(drv1 < drv_mid);
        try testing.expect(drv_mid - drv1 >= alloc_bytes * 3 / 2);
    }

    // Case B: alloc -> non-timing commitAndWait -> free (mirrors compressMtpToQ4)
    {
        var buf_old = try device.allocShared(alloc_bytes);
        const drv_before = device.driverCurrentAllocatedBytes();
        var buf_new = try device.allocShared(alloc_bytes / 4);
        defer buf_new.deinit();
        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                enc.end();
            }
            _ = try cmd.commitAndWait(null, "serve_bridge_reclaim");
        }
        buf_old.deinit();
        const drv_after = device.driverCurrentAllocatedBytes();
        try testing.expect(drv_after < drv_before);
        try testing.expect(drv_before - drv_after >= (alloc_bytes * 3 / 4) * 3 / 4);
    }

    // Case C: alloc -> blit copy + repeated non-timing commitAndWait -> free src (no VRAM growth)
    {
        var buf_old = try device.allocShared(alloc_bytes);
        const drv_before = device.driverCurrentAllocatedBytes();
        var buf_new = try device.allocShared(alloc_bytes / 4);
        defer buf_new.deinit();
        for (0..32) |_| {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            try cmd.encodeBlitCopy(&buf_old, 0, &buf_new, 0, 4096);
            _ = try cmd.commitAndWait(null, "serve_bridge_blit_reclaim");
        }
        buf_old.deinit();
        const drv_after = device.driverCurrentAllocatedBytes();
        try testing.expect(drv_after < drv_before);
        try testing.expect(drv_before - drv_after >= (alloc_bytes * 3 / 4) * 3 / 4);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "SERVE-OPT-3: Fast base64 LUT, VisionEmbedCache LRU, llmprobe params, stop semantics & decodeTokenSlice benchmark" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Fast single-pass LUT base64 decoder correctness (RFC 4648, URL-safe, unpadded, whitespace, errors) + 4 MiB benchmark.
    {
        const d1 = try serve.template.decodeBase64Fast(allocator, "Zm9vYmFy", 64);
        defer allocator.free(d1);
        try testing.expectEqualStrings("foobar", d1);

        const d2 = try serve.template.decodeBase64Fast(allocator, "Zm9vYg==", 64);
        defer allocator.free(d2);
        try testing.expectEqualStrings("foob", d2);

        const d3 = try serve.template.decodeBase64Fast(allocator, "Zm9vYg", 64);
        defer allocator.free(d3);
        try testing.expectEqualStrings("foob", d3);

        const d4 = try serve.template.decodeBase64Fast(allocator, "  -_-_\r\n", 64);
        defer allocator.free(d4);
        try testing.expectEqualSlices(u8, &.{ 0xFB, 0xFF, 0xBF }, d4);

        try testing.expectError(error.InvalidBase64Image, serve.template.decodeBase64Fast(allocator, "Zm9v!===", 64));
        try testing.expectError(error.InvalidBase64Image, serve.template.decodeBase64Fast(allocator, "A", 64));
        try testing.expectError(error.ImageTooLarge, serve.template.decodeBase64Fast(allocator, "Zm9vYmFy", 4));

        // 4 MiB image base64 throughput benchmark
        const raw_len: usize = 4 * 1024 * 1024;
        const raw = try allocator.alloc(u8, raw_len);
        defer allocator.free(raw);
        for (raw, 0..) |*b, idx| b.* = @intCast((idx * 73 + 19) & 0xFF);
        const enc_len = std.base64.standard.Encoder.calcSize(raw.len);
        const enc = try allocator.alloc(u8, enc_len);
        defer allocator.free(enc);
        _ = std.base64.standard.Encoder.encode(enc, raw);

        const t0 = Io.Timestamp.now(io, .awake).nanoseconds;
        const iters: usize = 5;
        for (0..iters) |_| {
            const dec = try serve.template.decodeBase64Fast(allocator, enc, raw_len);
            defer allocator.free(dec);
            try testing.expectEqual(raw_len, dec.len);
            try testing.expectEqual(raw[0], dec[0]);
            try testing.expectEqual(raw[raw_len - 1], dec[raw_len - 1]);
        }
        const elapsed_ns = Io.Timestamp.now(io, .awake).nanoseconds - t0;
        const ms_per_4m = @as(f64, @floatFromInt(elapsed_ns)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
        const gbps = (@as(f64, @floatFromInt(enc_len)) / (ms_per_4m * 1e-3)) / (1024.0 * 1024.0 * 1024.0);
        std.debug.print("\n  [SERVE-OPT-3] decodeBase64Fast 4MiB: {d:.2} ms ({d:.2} GiB/s)\n", .{ ms_per_4m, gbps });
    }

    // 2. VisionEmbedCache 8-entry LRU hit, touch-refresh, eviction, and lookup benchmark.
    {
        var cache = serve.VisionEmbedCache.init(allocator);
        defer cache.deinit();

        for (0..serve.vision_cache.VISION_CACHE_CAPACITY) |i| {
            var uri_buf: [48]u8 = undefined;
            const uri = try std.fmt.bufPrint(&uri_buf, "data:image/png;base64,img{d}", .{i});
            const key = serve.VisionCacheKey.fromDataUri(uri);
            const emb = [_]f32{ @floatFromInt(i), @floatFromInt(i + 1) };
            try cache.insert(io, key, &emb, 16, 2, 1, 4, 4);
        }

        // Touch img0 so img1 becomes the LRU victim.
        const k0 = serve.VisionCacheKey.fromDataUri("data:image/png;base64,img0");
        var hit0 = (try cache.lookup(io, allocator, k0)).?;
        defer hit0.deinit();
        try testing.expectEqual(@as(usize, 16), hit0.num_tokens);
        try testing.expectEqualSlices(f32, &.{ 0.0, 1.0 }, hit0.embeddings);

        // Insert 9th entry -> evicts img1, keeps img0.
        const k8 = serve.VisionCacheKey.fromDataUri("data:image/png;base64,img8");
        try cache.insert(io, k8, &.{ 8.0, 9.0 }, 32, 2, 1, 4, 8);
        const k1 = serve.VisionCacheKey.fromDataUri("data:image/png;base64,img1");
        try testing.expect((try cache.lookup(io, allocator, k1)) == null);

        const t_vc0 = Io.Timestamp.now(io, .awake).nanoseconds;
        const vc_iters: usize = 200;
        for (0..vc_iters) |_| {
            var h = (try cache.lookup(io, allocator, k0)).?;
            h.deinit();
        }
        const vc_us = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).nanoseconds - t_vc0)) / (@as(f64, @floatFromInt(vc_iters)) * 1_000.0);
        std.debug.print("  [SERVE-OPT-3] VisionEmbedCache LRU hit: {d:.2} us/lookup\n", .{vc_us});
    }

    // 3. OpenAI / llmprobe request parameters (`ignore_eos`, `min_tokens`, `stop_token_ids`,
    //    `reasoning.effort`, `thinking.type`, `input_text` / `input_image`) & stop-token semantics.
    {
        const body =
            \\{
            \\  "temperature": 0.6,
            \\  "ignore_eos": true,
            \\  "min_tokens": 32,
            \\  "stop_token_ids": [151645, 200007],
            \\  "reasoning": {"effort": "high"},
            \\  "messages": [
            \\    {"role": "user", "content": [
            \\      "bare text",
            \\      {"type": "input_text", "text": "hello"},
            \\      {"type": "input_image", "image_url": {"url": "data:image/png;base64,Zm9v"}}
            \\    ]}
            \\  ]
            \\}
        ;
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;

        const sp = try serve.RefractServer.parseSamplingParams(obj);
        try testing.expect(sp.ignore_eos);
        try testing.expectEqual(@as(usize, 32), sp.min_tokens);

        const stop_ids = try serve.RefractServer.parseStopTokenIds(allocator, obj);
        defer allocator.free(stop_ids);
        try testing.expectEqualSlices(u32, &.{ 151645, 200007 }, stop_ids);

        const topts = try serve.RefractServer.parseTemplateOptions(obj);
        try testing.expectEqualStrings("high", topts.reasoning_effort.?);

        var msg_arena = std.heap.ArenaAllocator.init(allocator);
        defer msg_arena.deinit();
        const msgs = try serve.server.parseChatMessages(msg_arena.allocator(), obj);
        try testing.expectEqual(@as(usize, 1), msgs.len);
        try testing.expectEqual(@as(usize, 3), msgs[0].parts.len);
        try testing.expectEqualStrings("bare text", msgs[0].parts[0].text);
        try testing.expectEqualStrings("hello", msgs[0].parts[1].text);
        try testing.expectEqualStrings("data:image/png;base64,Zm9v", msgs[0].parts[2].image_url);

        // `thinking: { "type": "disabled" }` disables thinking and sets reasoning_effort = "off".
        var p_dis = try std.json.parseFromSlice(std.json.Value, allocator, "{\"thinking\":{\"type\":\"disabled\"}}", .{});
        defer p_dis.deinit();
        const t_dis = try serve.RefractServer.parseTemplateOptions(p_dis.value.object);
        try testing.expectEqual(@as(?bool, false), t_dis.enable_thinking);
        try testing.expectEqualStrings("off", t_dis.reasoning_effort.?);

        // Stop semantics: min_tokens suppresses both EOS & stop_token_ids; ignore_eos suppresses EOS only.
        const sc = refract.generation.SessionConfig{
            .eos_token_id = 2,
            .ignore_eos = false,
            .min_tokens = 3,
            .stop_token_ids = &.{99},
        };
        try testing.expect(!sc.isStopToken(2, 0));
        try testing.expect(!sc.isStopToken(99, 2));
        try testing.expect(sc.isStopToken(2, 3));
        try testing.expect(sc.isStopToken(99, 3));

        const sc_ign = refract.generation.SessionConfig{
            .eos_token_id = 2,
            .ignore_eos = true,
            .min_tokens = 0,
            .stop_token_ids = &.{99},
        };
        try testing.expect(!sc_ign.isStopToken(2, 10));
        try testing.expect(sc_ign.isStopToken(99, 0));
    }

    // 4. Zero-allocation `Tokenizer.decodeTokenSlice` & `decodeInto` parity across Byte & Table tokenizers.
    {
        const btok = model.Tokenizer.byteTokenizer();
        try testing.expectEqualStrings("A", try btok.decodeTokenSlice('A', true));
        try testing.expectEqualStrings("", try btok.decodeTokenSlice(model.ByteTokenizer.EOS_ID, true));
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        try btok.decodeInto(allocator, &.{ 'H', 'i', model.ByteTokenizer.EOS_ID, '!' }, .{ .skip_special_tokens = true }, &buf);
        try testing.expectEqualStrings("Hi!", buf.items);
    }
}
