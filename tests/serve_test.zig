const std = @import("std");
const Io = std.Io;
const testing = std.testing;
const refract = @import("refract");

const cli = refract.cli;
const metal = refract.metal;
const model = refract.model;
const photon = refract.photon;
const generation = refract.generation;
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

    var host_w = try training.trainer.initTrainablePhotonWeights(allocator, cfg, 20261210);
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

test "SERVE-1: ChatML template formatting with system, multimodal user, assistant tool_calls, tool response, tools & base64 data URI" {
    const allocator = testing.allocator;

    const user_parts = [_]serve.ContentPart{
        .{ .text = "Describe this image." },
        .{ .image_url = "data:image/png;base64,aGVsbG8=" },
    };
    const asst_calls = [_]serve.ToolCall{
        .{ .id = "call_1", .name = "calculate", .arguments = "{\"expression\":\"2+2\"}" },
    };
    const msgs = [_]serve.ChatMessage{
        .{ .role = .system, .content = "Be concise." },
        .{ .role = .user, .parts = &user_parts },
        .{ .role = .assistant, .content = "", .tool_calls = &asst_calls },
        .{ .role = .tool, .content = "{\"result\":4}", .tool_call_id = "call_1" },
    };

    var formatted = try serve.formatChatPrompt(allocator, &msgs, &serve.BUILTIN_DEMO_TOOLS, .required, true);
    defer formatted.deinit(allocator);

    try testing.expect(std.mem.indexOf(u8, formatted.text, "<|im_start|>system\nBe concise.") != null);
    try testing.expect(std.mem.indexOf(u8, formatted.text, "\"name\":\"calculate\"") != null);
    try testing.expect(std.mem.indexOf(u8, formatted.text, "You have access to the following tools:") != null);
    try testing.expect(std.mem.indexOf(u8, formatted.text, "<|im_start|>user\nDescribe this image.<|im_end|>\n") != null);
    try testing.expect(std.mem.indexOf(u8, formatted.text, "<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\":\"2+2\"}}\n</tool_call>") != null);
    try testing.expect(std.mem.indexOf(u8, formatted.text, "<|im_start|>tool\n<tool_response>\n{\"result\":4}\n</tool_response><|im_end|>\n") != null);
    try testing.expect(std.mem.endsWith(u8, formatted.text, "<|im_start|>assistant\n"));
    try testing.expectEqual(@as(usize, 1), formatted.image_data_uris.len);

    const decoded_b64 = try serve.decodeBase64DataUri(allocator, formatted.image_data_uris[0]);
    defer allocator.free(decoded_b64);
    try testing.expectEqualStrings("hello", decoded_b64);

    // Security check: external URLs must be rejected offline.
    try testing.expectError(error.UnsupportedImageUri, serve.decodeBase64DataUri(allocator, "https://example.com/a.png"));
    try testing.expectError(error.UnsupportedImageUri, serve.decodeBase64DataUri(allocator, "file:///etc/passwd"));

    // Special token detection works gracefully on ByteTokenizer (absent tags return null).
    const btok = model.Tokenizer.byteTokenizer();
    const spec = serve.SpecialTokenIds.detect(&btok);
    try testing.expectEqual(@as(?u32, model.ByteTokenizer.EOS_ID), spec.eos);
    try testing.expectEqual(@as(?u32, null), spec.im_end);
    try testing.expectEqual(@as(?u32, model.ByteTokenizer.EOS_ID), spec.primaryStopTokenId());
}

test "SERVE-2: Streaming UTF-8 split-byte safety, exact stop holdback, multi tool_call parsing & malformed JSON fallback" {
    const allocator = testing.allocator;

    // 1. Split 4-byte emoji + 3-byte CJK + `<tool_call>` + `<|im_end|>` across 1-byte boundaries!
    {
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .user_stops = &.{"STOP!"},
            .include_chat_stops = true,
            .parse_tool_calls = true,
            .parse_reasoning = true,
            .enable_repetition_guard = true,
        });
        defer parser.deinit();

        const stream_bytes =
            "Hi \xf0\x9f\x9a\x80 \xe4\xb8\xad" ++
            "<tool_call>\n{\"name\":\"calculate\",\"arguments\":{\"expression\":\"3+4\"}}\n</tool_call>" ++
            "<tool_call>{\"name\":\"get_utc_time\",\"arguments\":{}}</tool_call>" ++
            "tail<|im_end|>SHOULD_NOT_APPEAR";

        var content: std.ArrayList(u8) = .empty;
        defer content.deinit(allocator);
        var calls: std.ArrayList(serve.ParsedToolCall) = .empty;
        defer {
            for (calls.items) |*tc| tc.deinit(allocator);
            calls.deinit(allocator);
        }

        for (stream_bytes) |b| {
            var delta = try parser.pushBytes(&.{b});
            defer delta.deinit(allocator);
            // Every emitted SSE content delta MUST be valid UTF-8 and never contain `<tool_call>` or `<|im_end|>`.
            try testing.expect(std.unicode.utf8ValidateSlice(delta.content));
            try testing.expect(std.mem.indexOf(u8, delta.content, "<tool_call>") == null);
            try testing.expect(std.mem.indexOf(u8, delta.content, "<|im_end|>") == null);
            try content.appendSlice(allocator, delta.content);
            for (delta.tool_calls) |tc| {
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

        try testing.expect(parser.isStopped());
        try testing.expectEqualStrings("Hi \xf0\x9f\x9a\x80 \xe4\xb8\xadtall"[0..13], content.items[0..13]);
        try testing.expectEqualStrings("Hi \xf0\x9f\x9a\x80 \xe4\xb8\xadtail", content.items);
        try testing.expectEqual(@as(usize, 2), calls.items.len);
        try testing.expectEqualStrings("call_1", calls.items[0].id);
        try testing.expectEqualStrings("calculate", calls.items[0].name);
        try testing.expectEqualStrings("{\"expression\":\"3+4\"}", calls.items[0].arguments);
        try testing.expectEqualStrings("call_2", calls.items[1].id);
        try testing.expectEqualStrings("get_utc_time", calls.items[1].name);
        try testing.expectEqualStrings("{}", calls.items[1].arguments);
    }

    // 2. Malformed JSON inside `<tool_call>` falls back cleanly to plain content (never drops or crashes).
    {
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .user_stops = &.{},
            .include_chat_stops = true,
            .parse_tool_calls = true,
            .parse_reasoning = true,
            .enable_repetition_guard = true,
        });
        defer parser.deinit();

        const bad = "Prefix <tool_call>{not valid json}</tool_call> suffix";
        var d1 = try parser.pushBytes(bad);
        defer d1.deinit(allocator);
        var d2 = try parser.finish();
        defer d2.deinit(allocator);

        var combined: std.ArrayList(u8) = .empty;
        defer combined.deinit(allocator);
        try combined.appendSlice(allocator, d1.content);
        try combined.appendSlice(allocator, d2.content);

        try testing.expectEqual(@as(usize, 0), d1.tool_calls.len);
        try testing.expectEqual(@as(usize, 0), d2.tool_calls.len);
        try testing.expectEqualStrings(bad, combined.items);
    }

    // 3. Per-request `call_id_prefix` produces unique cross-turn IDs (`call_7_1`, `call_7_2`).
    {
        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .user_stops = &.{},
            .include_chat_stops = true,
            .parse_tool_calls = true,
            .parse_reasoning = true,
            .enable_repetition_guard = true,
            .call_id_prefix = "call_7_",
        });
        defer parser.deinit();

        const payload = "<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}}</tool_call><tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"b\"}}</tool_call>";
        var d1 = try parser.pushBytes(payload);
        defer d1.deinit(allocator);
        var d2 = try parser.finish();
        defer d2.deinit(allocator);

        try testing.expectEqual(@as(usize, 2), d1.tool_calls.len);
        try testing.expectEqualStrings("call_7_1", d1.tool_calls[0].id);
        try testing.expectEqualStrings("call_7_2", d1.tool_calls[1].id);
    }
}

test "SERVE-3: Constrained JSON & Tool-Call Logit Mask guarantees 100% valid JSON and declared tool name on real MetalSession" {
    const allocator = testing.allocator;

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
    var vocab_table = try serve.VocabByteTable.init(allocator, &tok);
    defer vocab_table.deinit();

    var session = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, .{
        .mode = .rec_gen,
        .max_context_tokens = 256,
        .eos_token_id = tok.eosId(),
        .retain_encoder_for_multiturn = true,
        .sampling = .{ .mode = .greedy, .seed = 7 },
    }, .f32);
    defer session.deinit();

    const prompt_ids = try tok.encode(allocator, "User: call calculate now.");
    defer allocator.free(prompt_ids);

    // Part A: `response_format = json_object` produces 100% parseable JSON object.
    {
        var mask = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vocab_table, .json_object, .{}, 48);
        defer mask.deinit();
        session.setLogitProcessor(mask.logitProcessor());
        defer session.setLogitProcessor(null);

        try session.prefill(prompt_ids);
        var gen = try session.generate(allocator, .{ .max_new_tokens = 48 });
        defer gen.deinit();

        const text = try tok.decode(allocator, gen.tokens);
        defer allocator.free(text);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, text, .{});
        defer parsed.deinit();
        try testing.expect(parsed.value == .object);
    }

    // Part B: `tool_call_required` with declared tools produces valid `<tool_call>` JSON matching declared name!
    {
        const tool_specs = [_]serve.json_mask.ToolConstraintSpec{
            .{ .name = "calculate", .parameters_json = null },
            .{ .name = "get_utc_time", .parameters_json = null },
        };
        var mask = try serve.ConstrainedJsonMask.initWithOptions(allocator, &vocab_table, .tool_call_required, .{ .tools = &tool_specs }, 96);
        defer mask.deinit();
        session.setLogitProcessor(mask.logitProcessor());
        defer session.setLogitProcessor(null);

        try session.prefill(prompt_ids);
        var gen = try session.generate(allocator, .{ .max_new_tokens = 96 });
        defer gen.deinit();

        const text = try tok.decode(allocator, gen.tokens);
        defer allocator.free(text);

        var parser = try serve.StreamParser.initWithOptions(allocator, .{
            .user_stops = &.{},
            .include_chat_stops = true,
            .parse_tool_calls = true,
            .parse_reasoning = true,
            .enable_repetition_guard = true,
        });
        defer parser.deinit();
        var d1 = try parser.pushBytes(text);
        defer d1.deinit(allocator);
        var d2 = try parser.finish();
        defer d2.deinit(allocator);

        const calls = if (d1.tool_calls.len > 0) d1.tool_calls else d2.tool_calls;
        try testing.expectEqual(@as(usize, 1), calls.len);
        const matched_declared = std.mem.eql(u8, calls[0].name, "calculate") or std.mem.eql(u8, calls[0].name, "get_utc_time");
        try testing.expect(matched_declared);

        var parsed_args = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed_args.deinit();
        try testing.expect(parsed_args.value == .object);
    }

    // Part C: Deadlock safety on a tiny vocabulary lacking '{' (must never mask all logits to -inf).
    {
        const tiny_pieces = [_][]const u8{ "a", "b", "<eos>" };
        var tiny_tok = try model.Tokenizer.tableTokenizer(allocator, &tiny_pieces, .{ .eos_id = 2 });
        defer tiny_tok.deinit();
        var tiny_table = try serve.VocabByteTable.init(allocator, &tiny_tok);
        defer tiny_table.deinit();
        var tiny_mask = try serve.ConstrainedJsonMask.initWithOptions(allocator, &tiny_table, .json_object, .{}, 16);
        defer tiny_mask.deinit();

        var logits = [_]f32{ 0.5, 1.2, -0.3 };
        tiny_mask.applyMask(&logits);
        for (logits) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "SERVE-4: Coarse Prefix Cache exact parity (<= 1e-4, identical tokens) for FP32 & INT8 KV + sparse recall + LRU eviction" {
    const allocator = testing.allocator;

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
    const meta_stride = try weights.config.cumStride(weights.config.num_levels);

    const turn1_text = "System: You are Refract. User: Explain coarse prefix caching in PHOTON.";
    const turn2_text = turn1_text ++ " Assistant: Coarse KV is compact. User: Now summarize.";

    const turn1_ids = try tok.encode(allocator, turn1_text);
    defer allocator.free(turn1_ids);
    const turn2_ids = try tok.encode(allocator, turn2_text);
    defer allocator.free(turn2_ids);

    inline for ([_]metal.KvPrecision{ .f32, .i8 }) |kv_prec| {
        var cache = serve.CoarsePrefixCache.init(allocator, .{ .max_entries = 2 });
        defer cache.deinit();

        // 1. Uncached reference prefill + 12 greedy tokens on full Turn 2 prompt.
        var ref_sess = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .ignore_eos = true,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy },
        }, kv_prec);
        defer ref_sess.deinit();

        try ref_sess.prefill(turn2_ids);
        const ref_logits = try allocator.dupe(f32, try ref_sess.nextLogits());
        defer allocator.free(ref_logits);
        var ref_gen = try ref_sess.generate(allocator, .{ .max_new_tokens = 12 });
        defer ref_gen.deinit();

        // 2. Cached multi-turn flow: Turn 1 captures aligned prefix -> Turn 2 hits cache!
        var sess = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, .{
            .mode = .rec_gen,
            .max_context_tokens = 256,
            .ignore_eos = true,
            .retain_encoder_for_multiturn = true,
            .sampling = .{ .mode = .greedy },
        }, kv_prec);
        defer sess.deinit();

        var snap1: ?metal.MetalPrefixSnapshot = null;
        try sess.prefillWithPrefixCache(turn1_ids, null, 0, &snap1);
        try testing.expect(snap1 != null);
        try cache.insert(snap1.?);
        snap1 = null;

        const match = cache.matchLongestAligned(turn2_ids, meta_stride, kv_prec, true) orelse return error.ExpectedPrefixCacheHit;
        try testing.expect(match.matched_tokens >= meta_stride);
        try testing.expectEqual(@as(usize, 0), match.matched_tokens % meta_stride);

        var snap2: ?metal.MetalPrefixSnapshot = null;
        try sess.prefillWithPrefixCache(turn2_ids, match.snapshot, match.matched_tokens, &snap2);
        try testing.expectEqual(match.matched_tokens, sess.last_prefill_cached_tokens);
        if (snap2) |s2| {
            try cache.insert(s2);
            snap2 = null;
        }

        const cached_logits = try sess.nextLogits();
        var max_err: f32 = 0.0;
        for (ref_logits, cached_logits) |a, b| {
            const diff = @abs(a - b);
            if (diff > max_err) max_err = diff;
        }
        try testing.expect(max_err <= 1e-4);

        var cached_gen = try sess.generate(allocator, .{ .max_new_tokens = 12 });
        defer cached_gen.deinit();
        try testing.expectEqualSlices(u32, ref_gen.tokens, cached_gen.tokens);

        // Verify LRU eviction bound (`max_entries = 2`).
        const other1 = try tok.encode(allocator, "Disjoint conversation alpha with enough tokens for alignment.");
        defer allocator.free(other1);
        const other2 = try tok.encode(allocator, "Disjoint conversation beta with enough tokens for alignment.");
        defer allocator.free(other2);

        var so1: ?metal.MetalPrefixSnapshot = null;
        try sess.prefillWithPrefixCache(other1, null, 0, &so1);
        try cache.insert(so1.?);
        var so2: ?metal.MetalPrefixSnapshot = null;
        try sess.prefillWithPrefixCache(other2, null, 0, &so2);
        try cache.insert(so2.?);

        const st = cache.stats();
        try testing.expectEqual(@as(usize, 2), st.entries);
        try testing.expect(st.evictions >= 1);
        try testing.expectEqual(@as(u64, 1), st.hits);
    }
}

test "SERVE-5: Safe local tools & automated --demo-tools multi-turn workflow with prefix-cache hit" {
    const allocator = testing.allocator;
    const io = testing.io;

    try testing.expectApproxEqAbs(@as(f64, 4015.0), try serve.evalSafeArithmetic("137 * 29 + 42"), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 9.0), try serve.evalSafeArithmetic("(10 + 2) * 3 / 4"), 1e-9);
    try testing.expectError(error.DivisionByZero, serve.evalSafeArithmetic("10 / 0"));
    try testing.expectError(error.InvalidExpression, serve.evalSafeArithmetic("10 + abc"));

    const calc_res = try serve.executeBuiltinTool(allocator, io, "calculate", "{\"expression\":\"137 * 29 + 42\"}");
    defer allocator.free(calc_res);
    try testing.expect(std.mem.indexOf(u8, calc_res, "4015") != null);

    const time_res = try serve.executeBuiltinTool(allocator, io, "get_utc_time", "{}");
    defer allocator.free(time_res);
    try testing.expect(std.mem.indexOf(u8, time_res, "utc_time") != null);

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
    var vocab_table = try serve.VocabByteTable.init(allocator, &tok);
    defer vocab_table.deinit();
    var cache = serve.CoarsePrefixCache.init(allocator, .{});
    defer cache.deinit();

    var session = try metal.MetalSession.initWithKvPrecision(allocator, &device, &kernels, null, &weights, .{
        .mode = .rec_gen,
        .max_context_tokens = 2048,
        .eos_token_id = tok.eosId(),
        .retain_encoder_for_multiturn = true,
        .sampling = .{ .mode = .greedy },
    }, .f32);
    defer session.deinit();

    var out_buf: [8192]u8 = undefined;
    var w = Io.Writer.fixed(&out_buf);
    const summary = try serve.runDemoToolsWorkflow(
        allocator,
        io,
        &session,
        &tok,
        &vocab_table,
        &cache,
        "You are Refract.",
        24,
        &w,
    );
    try testing.expectEqual(@as(usize, 1), summary.tool_calls_executed);
    try testing.expect(summary.prefix_cache_hits >= 1);
    try testing.expect(summary.cached_prompt_tokens > 0);
}

test "SERVE-6: Live loopback HTTP/1.1 Server E2E (health, models, errors, completions, concurrent SSE chat, required tool_call, prefix-cache hit, 0 leaks)" {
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

    var srv = try serve.RefractServer.init(allocator, io, &device, &kernels, &weights, &tok, .{
        .host = "127.0.0.1",
        .port = 0, // ephemeral loopback port
        .model_id = "refract-test-fixture",
        .max_concurrency = 4,
        .max_context_tokens = 1024,
        .max_body_bytes = 65536,
        .kv_precision = .f32,
        .retain_encoder_for_multiturn = true,
        .prefix_cache = .{ .max_entries = 8 },
    });
    defer srv.deinit();

    try srv.startBackground();
    const port = srv.boundPort();
    try testing.expect(port > 0);

    // 1. GET /health
    {
        const resp = try sendRawHttpRequest(allocator, io, port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
        try testing.expectEqualStrings("refract-test-fixture", parsed.value.object.get("model").?.string);
    }

    // 2. GET /v1/models
    {
        const resp = try sendRawHttpRequest(allocator, io, port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        try testing.expect(std.mem.indexOf(u8, body, "\"refract-test-fixture\"") != null);
    }

    // 3. Error handling: 404, 405, 400 (malformed JSON), 413 (oversized body)
    {
        const r404 = try sendRawHttpRequest(allocator, io, port, "GET /nope HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(r404);
        try testing.expect(std.mem.startsWith(u8, r404, "HTTP/1.1 404"));

        const r405 = try sendRawHttpRequest(allocator, io, port, "GET /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(r405);
        try testing.expect(std.mem.startsWith(u8, r405, "HTTP/1.1 405"));

        const bad_json = "{not-json";
        const req400 = try std.fmt.allocPrint(
            allocator,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ bad_json.len, bad_json },
        );
        defer allocator.free(req400);
        const r400 = try sendRawHttpRequest(allocator, io, port, req400);
        defer allocator.free(r400);
        try testing.expect(std.mem.startsWith(u8, r400, "HTTP/1.1 400"));

        const req413 = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 999999\r\nConnection: close\r\n\r\n";
        const r413 = try sendRawHttpRequest(allocator, io, port, req413);
        defer allocator.free(r413);
        try testing.expect(std.mem.startsWith(u8, r413, "HTTP/1.1 413"));
    }

    // 4. POST /v1/completions (non-streaming JSON & streaming SSE)
    {
        const payload = "{\"model\":\"refract-test-fixture\",\"prompt\":\"Hello Refract!\",\"max_tokens\":8,\"temperature\":0}";
        const req = try std.fmt.allocPrint(
            allocator,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ payload.len, payload },
        );
        defer allocator.free(req);
        const resp = try sendRawHttpRequest(allocator, io, port, req);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("text_completion", parsed.value.object.get("object").?.string);

        const sse_payload = "{\"model\":\"refract-test-fixture\",\"prompt\":\"Hello Refract!\",\"max_tokens\":6,\"stream\":true}";
        const sse_req = try std.fmt.allocPrint(
            allocator,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ sse_payload.len, sse_payload },
        );
        defer allocator.free(sse_req);
        const sse_resp = try sendRawHttpRequest(allocator, io, port, sse_req);
        defer allocator.free(sse_resp);
        try testing.expect(std.mem.startsWith(u8, sse_resp, "HTTP/1.1 200 OK"));
        try testing.expect(std.mem.indexOf(u8, sse_resp, "text/event-stream") != null);
        try testing.expect(std.mem.indexOf(u8, sse_resp, "data: [DONE]\n\n") != null);
    }

    // 5. Two concurrent streaming SSE `POST /v1/chat/completions` requests (batched_nax!)
    {
        const ClientArg = struct {
            alloc: std.mem.Allocator,
            io: Io,
            port: u16,
            payload: []const u8,
            ok: bool = false,
        };
        const runClient = struct {
            fn f(arg: *ClientArg) void {
                const req = std.fmt.allocPrint(
                    arg.alloc,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                    .{ arg.payload.len, arg.payload },
                ) catch return;
                defer arg.alloc.free(req);
                const resp = sendRawHttpRequest(arg.alloc, arg.io, arg.port, req) catch return;
                defer arg.alloc.free(resp);
                arg.ok = std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK") and
                    std.mem.indexOf(u8, resp, "chat.completion.chunk") != null and
                    std.mem.indexOf(u8, resp, "data: [DONE]\n\n") != null;
            }
        }.f;

        var a1 = ClientArg{
            .alloc = allocator,
            .io = io,
            .port = port,
            .payload = "{\"model\":\"refract-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"First concurrent request.\"}],\"max_tokens\":10,\"stream\":true}",
        };
        var a2 = ClientArg{
            .alloc = allocator,
            .io = io,
            .port = port,
            .payload = "{\"model\":\"refract-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"Second concurrent request.\"}],\"max_tokens\":10,\"stream\":true}",
        };
        const t1 = try std.Thread.spawn(.{}, runClient, .{&a1});
        const t2 = try std.Thread.spawn(.{}, runClient, .{&a2});
        t1.join();
        t2.join();
        try testing.expect(a1.ok);
        try testing.expect(a2.ok);
    }

    // 6. Constrained `tool_choice: "required"` round-trip + 2nd-turn coarse prefix-cache hit!
    {
        const turn1_body =
            "{\"model\":\"refract-test-fixture\"," ++
            "\"messages\":[{\"role\":\"system\",\"content\":\"You are Refract.\"},{\"role\":\"user\",\"content\":\"Compute 137*29+42 using calculate.\"}]," ++
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"calculate\",\"description\":\"Arithmetic\",\"parameters\":{\"type\":\"object\"}}}]," ++
            "\"tool_choice\":\"required\",\"max_tokens\":160}";
        const req1 = try std.fmt.allocPrint(
            allocator,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ turn1_body.len, turn1_body },
        );
        defer allocator.free(req1);
        const resp1 = try sendRawHttpRequest(allocator, io, port, req1);
        defer allocator.free(resp1);
        try testing.expect(std.mem.startsWith(u8, resp1, "HTTP/1.1 200 OK"));

        const body1 = try httpBodySlice(resp1);
        var p1 = try std.json.parseFromSlice(std.json.Value, allocator, body1, .{});
        defer p1.deinit();
        const ch0 = p1.value.object.get("choices").?.array.items[0].object;
        try testing.expectEqualStrings("tool_calls", ch0.get("finish_reason").?.string);
        const comp1_toks = p1.value.object.get("usage").?.object.get("completion_tokens").?.integer;
        // Constrained tool call must stop immediately on primary EOS rather than wasting full max_tokens (160).
        try testing.expect(comp1_toks > 0 and comp1_toks < 160);
        const tc0 = ch0.get("message").?.object.get("tool_calls").?.array.items[0].object;
        const fn_obj = tc0.get("function").?.object;
        try testing.expectEqualStrings("calculate", fn_obj.get("name").?.string);
        const args_str = fn_obj.get("arguments").?.string;
        var parsed_args = try std.json.parseFromSlice(std.json.Value, allocator, args_str, .{});
        defer parsed_args.deinit();
        try testing.expect(parsed_args.value == .object);

        // Turn 2 extends the exact conversation with the tool result -> MUST hit coarse prefix cache!
        const turn2_body =
            "{\"model\":\"refract-test-fixture\"," ++
            "\"messages\":[" ++
            "{\"role\":\"system\",\"content\":\"You are Refract.\"}," ++
            "{\"role\":\"user\",\"content\":\"Compute 137*29+42 using calculate.\"}," ++
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"calculate\",\"arguments\":\"{}\"}}]}," ++
            "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"{\\\"result\\\":4015}\"}" ++
            "]," ++
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"calculate\",\"description\":\"Arithmetic\",\"parameters\":{\"type\":\"object\"}}}]," ++
            "\"tool_choice\":\"none\",\"max_tokens\":8}";
        const req2 = try std.fmt.allocPrint(
            allocator,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ turn2_body.len, turn2_body },
        );
        defer allocator.free(req2);
        const resp2 = try sendRawHttpRequest(allocator, io, port, req2);
        defer allocator.free(resp2);
        try testing.expect(std.mem.startsWith(u8, resp2, "HTTP/1.1 200 OK"));

        const body2 = try httpBodySlice(resp2);
        var p2 = try std.json.parseFromSlice(std.json.Value, allocator, body2, .{});
        defer p2.deinit();
        const cached_toks = p2.value.object.get("usage").?.object.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer;
        try testing.expect(cached_toks > 0);

        // 7. Mid-stream client disconnect cancellation: drop TCP socket after receiving initial SSE chunk
        //    and verify the server cancels the in-flight GPU session cleanly (active_requests -> 0, 0 leaks).
        {
            const disc_payload = "{\"model\":\"refract-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"Stream many tokens for disconnect cancellation test.\"}],\"max_tokens\":128,\"stream\":true}";
            const disc_req = try std.fmt.allocPrint(
                allocator,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ disc_payload.len, disc_payload },
            );
            defer allocator.free(disc_req);

            const addr = try Io.net.IpAddress.parse("127.0.0.1", port);
            const stream = try addr.connect(io, .{ .mode = .stream, .protocol = .tcp });
            var wbuf: [1024]u8 = undefined;
            var sw = stream.writer(io, &wbuf);
            try sw.interface.writeAll(disc_req);
            try sw.interface.flush();

            var rbuf: [512]u8 = undefined;
            var sr = stream.reader(io, &rbuf);
            var first_bytes: [64]u8 = undefined;
            const n_read = sr.interface.readSliceShort(&first_bytes) catch 0;
            try testing.expect(n_read > 0);
            // Abruptly disconnect client mid-stream.
            stream.close(io);
            io.sleep(.fromMilliseconds(100), .awake) catch {};
        }

        // Check /health reports prefix_cache_hits >= 1 and active_requests == 0 after disconnect.
        const hresp = try sendRawHttpRequest(allocator, io, port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(hresp);
        const hbody = try httpBodySlice(hresp);
        var hp = try std.json.parseFromSlice(std.json.Value, allocator, hbody, .{});
        defer hp.deinit();
        try testing.expect(hp.value.object.get("prefix_cache_hits").?.integer >= 1);
        try testing.expectEqual(@as(i64, 0), hp.value.object.get("active_requests").?.integer);
    }

    srv.stop();
}

test "SERVE-7: CLI argument parsing for refract serve and refract chat" {
    const serve_cmd = try cli.parseArgs(&.{ "serve", "--model", "m.rfrt" });
    switch (serve_cmd) {
        .serve => |o| {
            try testing.expectEqualStrings("m.rfrt", o.model_path);
            try testing.expectEqualStrings("127.0.0.1", o.host);
            try testing.expectEqual(@as(u16, 8080), o.port);
            try testing.expect(o.keep_lower_encoders);
        },
        else => return error.UnexpectedCommand,
    }

    const chat_cmd = try cli.parseArgs(&.{ "chat", "--model", "m.rfrt", "--demo-tools", "--max-tokens", "64" });
    switch (chat_cmd) {
        .chat => |o| {
            try testing.expectEqualStrings("m.rfrt", o.model_path);
            try testing.expect(o.demo_tools);
            try testing.expect(o.enable_tools);
            try testing.expectEqual(@as(usize, 64), o.max_tokens);
        },
        else => return error.UnexpectedCommand,
    }

    try testing.expectError(error.MissingArgument, cli.parseArgs(&.{"serve"}));
    try testing.expectError(error.MissingArgument, cli.parseArgs(&.{"chat"}));
}
