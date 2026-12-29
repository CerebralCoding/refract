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

test "SERVE-8: Sampling, thinking, and raw tool JSON parity with mlx-serve" {
    const allocator = testing.allocator;

    // 1. `repeat_penalty` alias, `top_k: 0` disabled, and `temperature: 0.0` forced greedy even with `top_k: 20`
    {
        var p1 = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            \\{"temperature": 0.0, "top_k": 20, "top_p": 0.9, "min_p": 0.05, "repeat_penalty": 1.15}
        ,
            .{},
        );
        defer p1.deinit();
        const res1 = try serve.server.RefractServer.parseSamplingParams(p1.value.object);
        try testing.expectEqual(generation.SamplingMode.greedy, res1.sampling.mode);
        try testing.expectApproxEqAbs(@as(f32, 1.15), res1.sampling.repetition_penalty, 1e-6);

        var p2 = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            \\{"temperature": 0.7, "top_k": 0, "repetition_penalty": null, "repeat_penalty": 1.25}
        ,
            .{},
        );
        defer p2.deinit();
        const res2 = try serve.server.RefractServer.parseSamplingParams(p2.value.object);
        try testing.expectEqual(generation.SamplingMode.stochastic, res2.sampling.mode);
        try testing.expectEqual(@as(?usize, null), res2.sampling.top_k);
        try testing.expectApproxEqAbs(@as(f32, 0.7), res2.sampling.temperature, 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 1.25), res2.sampling.repetition_penalty, 1e-6);

        // `repetition_penalty` takes precedence over `repeat_penalty` when both non-null
        var p3 = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            \\{"top_k": 0, "repetition_penalty": 1.05, "repeat_penalty": 1.9}
        ,
            .{},
        );
        defer p3.deinit();
        const res3 = try serve.server.RefractServer.parseSamplingParams(p3.value.object);
        try testing.expectEqual(generation.SamplingMode.greedy, res3.sampling.mode);
        try testing.expectEqual(@as(?usize, null), res3.sampling.top_k);
        try testing.expectApproxEqAbs(@as(f32, 1.05), res3.sampling.repetition_penalty, 1e-6);

        // Negative `top_k` remains invalid
        var p_bad = try std.json.parseFromSlice(std.json.Value, allocator,
            \\{"top_k": -1}
        , .{});
        defer p_bad.deinit();
        try testing.expectError(error.InvalidSamplingParam, serve.server.RefractServer.parseSamplingParams(p_bad.value.object));
    }

    // 2. `reasoning_effort` preserves raw value at parse time and normalizes per template vocabulary:
    //    - Qwen4-style templates (`off`/`low`/`high`): `"none" -> "off"`, `"minimal" -> "low"`, `"medium" -> "high"`
    //    - Qwen3.8-style templates (`none`/`low`/`medium`/`high`/`xhigh`): `"medium"` & `"none"` stay verbatim, `"minimal" -> "low"`
    {
        var p_top = try std.json.parseFromSlice(std.json.Value, allocator,
            \\{"reasoning_effort": "none"}
        , .{});
        defer p_top.deinit();
        const o_top = try serve.server.RefractServer.parseTemplateOptions(p_top.value.object);
        try testing.expectEqualStrings("none", o_top.reasoning_effort.?);

        var p_med = try std.json.parseFromSlice(std.json.Value, allocator,
            \\{"reasoning_effort": "medium"}
        , .{});
        defer p_med.deinit();
        const o_med = try serve.server.RefractServer.parseTemplateOptions(p_med.value.object);
        try testing.expectEqualStrings("medium", o_med.reasoning_effort.?);

        var p_min = try std.json.parseFromSlice(std.json.Value, allocator,
            \\{"reasoning_effort": "minimal"}
        , .{});
        defer p_min.deinit();
        const o_min = try serve.server.RefractServer.parseTemplateOptions(p_min.value.object);
        try testing.expectEqualStrings("minimal", o_min.reasoning_effort.?);

        var p_kw = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            \\{"chat_template_kwargs": {"reasoning_effort": "none", "preserve_thinking": true}}
        ,
            .{},
        );
        defer p_kw.deinit();
        const o_kw = try serve.server.RefractServer.parseTemplateOptions(p_kw.value.object);
        try testing.expectEqualStrings("none", o_kw.reasoning_effort.?);
        try testing.expectEqual(@as(?bool, true), o_kw.preserve_thinking);

        var q4_tmpl = try serve.template.ChatTemplate.compileSource(
            allocator,
            "{% if reasoning_effort == 'off' %}OFF{% elif reasoning_effort == 'low' %}LOW{% elif reasoning_effort == 'high' %}HIGH{% endif %}",
            null,
            null,
        );
        defer q4_tmpl.deinit();
        try testing.expectEqualStrings("off", q4_tmpl.normalizeReasoningEffort("none"));
        try testing.expectEqualStrings("high", q4_tmpl.normalizeReasoningEffort("medium"));
        try testing.expectEqualStrings("low", q4_tmpl.normalizeReasoningEffort("minimal"));

        var q38_tmpl = try serve.template.ChatTemplate.compileSource(
            allocator,
            "{% if reasoning_effort in ['low', 'medium', 'high', 'xhigh'] %}OK{% elif reasoning_effort == 'none' %}NONE{% endif %}",
            null,
            null,
        );
        defer q38_tmpl.deinit();
        try testing.expectEqualStrings("none", q38_tmpl.normalizeReasoningEffort("none"));
        try testing.expectEqualStrings("medium", q38_tmpl.normalizeReasoningEffort("medium"));
        try testing.expectEqualStrings("low", q38_tmpl.normalizeReasoningEffort("minimal"));
    }

    // 3. `message.reasoning` accepted alongside `message.reasoning_content`
    {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var pm = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            \\{"messages": [
            \\  {"role": "assistant", "content": "answer1", "reasoning": "step-by-step A"},
            \\  {"role": "assistant", "content": "answer2", "reasoning_content": "step-by-step B", "reasoning": "ignored"}
            \\]}
        ,
            .{},
        );
        defer pm.deinit();
        const msgs = try serve.server.parseChatMessages(arena, pm.value.object);
        try testing.expectEqual(@as(usize, 2), msgs.len);
        try testing.expectEqualStrings("step-by-step A", msgs[0].reasoning_content.?);
        try testing.expectEqualStrings("step-by-step B", msgs[1].reasoning_content.?);
    }

    // 4. Raw parsed tool JSON fields (`strict`, omit `"description":""` when absent) preserved into Jinja
    {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var pt = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            \\{"tools": [
            \\  {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}, "strict": true}},
            \\  {"type": "function", "function": {"name": "glob", "description": "Find files", "parameters": {"type": "object"}}}
            \\]}
        ,
            .{},
        );
        defer pt.deinit();
        const tools = try serve.server.parseTools(arena, pt.value.object);
        try testing.expectEqual(@as(usize, 2), tools.len);
        try testing.expect(tools[0].raw_json != null);
        try testing.expect(std.mem.indexOf(u8, tools[0].raw_json.?, "\"strict\":true") != null);
        try testing.expect(std.mem.indexOf(u8, tools[0].raw_json.?, "\"description\"") == null);

        var ct = try serve.template.ChatTemplate.compileSource(
            allocator,
            "{% for tool in tools %}{{ tool | tojson }}\n{% endfor %}",
            null,
            null,
        );
        defer ct.deinit();

        const msgs = [_]serve.template.ChatMessage{.{ .role = .user, .content = "hi" }};
        var rendered = try serve.template.renderChatPrompt(allocator, &msgs, tools, .auto, .{
            .chat_template = &ct,
            .add_generation_prompt = false,
        });
        defer rendered.deinit(allocator);

        // First tool MUST preserve `"strict": true` and MUST NOT inject `"description": ""`!
        const nl = std.mem.indexOfScalar(u8, rendered.text, '\n') orelse return error.TestUnexpectedResult;
        const line0 = rendered.text[0..nl];
        const line1 = rendered.text[nl + 1 ..];
        try testing.expect(std.mem.indexOf(u8, line0, "\"strict\"") != null);
        try testing.expect(std.mem.indexOf(u8, line0, "\"description\"") == null);
        try testing.expect(std.mem.indexOf(u8, line1, "\"description\"") != null);
        try testing.expect(std.mem.indexOf(u8, line1, "Find files") != null);
    }
}

test "SERVE-9: Qwen4 DFlash-2 adaptive K (1..7), tap-skip > sliding_window, decode-end 100% prefix reuse, & stop-token rollback" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    // 1. Unit-check trap-free `DFlash2VerifyKController` across full K in 1..7 ramp, cooldown, and headroom
    {
        var ctrl = serve.q4_backend.DFlash2VerifyKController{};
        try testing.expectEqual(@as(usize, 0), ctrl.currentK(0));
        try testing.expectEqual(@as(usize, 4), ctrl.currentK(7));
        ctrl.recordStep(4, 2, 7); // partial accept keeps +1 headroom (`3`)
        try testing.expectEqual(@as(usize, 3), ctrl.currentK(7));
        ctrl.recordStep(3, 0, 7); // single zero-accept steps down to floor 2
        try testing.expectEqual(@as(usize, 2), ctrl.currentK(7));
        ctrl.recordStep(2, 0, 7); // second consecutive zero-accept cools down to 1
        try testing.expectEqual(@as(usize, 1), ctrl.currentK(7));
        ctrl.recordStep(1, 1, 7); // all-accepted jumps 1 -> 3 -> 5 -> 7
        try testing.expectEqual(@as(usize, 3), ctrl.currentK(7));
        ctrl.recordStep(3, 3, 7);
        try testing.expectEqual(@as(usize, 5), ctrl.currentK(7));
        ctrl.recordStep(5, 5, 7);
        try testing.expectEqual(@as(usize, 7), ctrl.currentK(7));
        try testing.expectEqual(@as(usize, 3), ctrl.currentK(3));
    }

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        const qwen4 = refract.qwen4;
        const qwen38 = refract.qwen38;

        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
        var q4_cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 1024,
            .bos_token_id = 126,
            .eos_token_id = 126,
            .stop_token_ids = .{ 127, 126, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 4, 2, 2 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 16,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 64,
            .linear_value_head_dim = 64,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 8,
            .num_experts_per_tok = 2,
            .moe_intermediate_size = 256,
            .shared_expert_intermediate_size = 256,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = true,
            .ple_layer_idx = 1,
            .ple_embed_dim = 256,
            .ple_conv_kernel_size = 4,
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .ngram_vocab_size_base = 64,
            .ple_seed = 1234,
            .has_vision = false,
        };
        defer q4_cfg.deinit();

        var q4_host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, q4_cfg, 0x5E20_4001);
        defer q4_host.deinit();

        const df_cfg = qwen38.dflash2.DFlash2Config{
            .hidden_size = q4_cfg.hidden_size,
            .intermediate_size = 512,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .vocab_size = q4_cfg.vocab_size,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 32,
            .block_size = 8,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .selector_rank = 32,
            .selector_top_k = 8,
            .mask_token_id = 125,
            .target_layer_ids = .{ 0, 2, 0, 0, 0, 0, 0, 0 },
            .num_target_taps = 2,
            .num_target_layers = q4_cfg.num_hidden_layers,
        };
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0x5E20_2026);
        defer df_host.deinit();

        const tmp_path = "zig-out/test-serve-q4-parity.rfrt";
        try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, tmp_path, &q4_host, &df_host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var engine = try serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 384,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .cascade,
            .draft_k = 7,
            .dflash2_dir = null,
            .use_wy64_prefill = false,
        });
        defer engine.destroy();

        var ref_engine = try serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 384,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .none,
            .use_wy64_prefill = false,
        });
        defer ref_engine.destroy();

        const Sink = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            fn push(ctx: *anyopaque, tok: u32, _: ?generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
            }
        };
        var cancel = std.atomic.Value(bool).init(false);
        var stop_srv = std.atomic.Value(bool).init(false);

        // 2. Prompt > DFlash-2 `sliding_window=32` exercises non-tapped `sess.prefill` + tapped tail
        var long_p: [52]u32 = undefined;
        for (&long_p, 0..) |*dst, i| dst.* = @intCast((i * 7 + 3) % 110);

        var sink_long = Sink{ .alloc = allocator };
        defer sink_long.toks.deinit(allocator);
        var sink_long_ref = Sink{ .alloc = allocator };
        defer sink_long_ref.toks.deinit(allocator);

        const out_long = try engine.runRequest(.{
            .prompt = &long_p,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_long), .push_fn = Sink.push },
            .io = io,
        });
        _ = try ref_engine.runRequest(.{
            .prompt = &long_p,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_long_ref), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 10), out_long.tokens_emitted);
        try testing.expectEqualSlices(u32, sink_long_ref.toks.items, sink_long.toks.items);
        try testing.expectEqual(engine.session.pos, engine.active_tokens.items.len);
        try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

        // Save Turn-1 decode-end tokens (prompt + committed output) and verify BOTH prefill-end and decode-end slots exist!
        const t1_decode_len = engine.active_tokens.items.len;
        try testing.expect(t1_decode_len > long_p.len);
        const t1_decode_tokens = try allocator.dupe(u32, engine.active_tokens.items);
        defer allocator.free(t1_decode_tokens);
        try testing.expect(engine.statsSnapshot().cached_prefix_slots >= 2);

        // 3. Turn 2a: Exact prompt + output continuation -> 100% live reuse (`cached_prompt_tokens == t1_decode_len`)!
        var t2_prompt = try allocator.alloc(u32, t1_decode_len + 4);
        defer allocator.free(t2_prompt);
        @memcpy(t2_prompt[0..t1_decode_len], t1_decode_tokens);
        t2_prompt[t1_decode_len + 0] = 81;
        t2_prompt[t1_decode_len + 1] = 82;
        t2_prompt[t1_decode_len + 2] = 83;
        t2_prompt[t1_decode_len + 3] = 84;

        var sink_t2 = Sink{ .alloc = allocator };
        defer sink_t2.toks.deinit(allocator);
        var sink_t2_ref = Sink{ .alloc = allocator };
        defer sink_t2_ref.toks.deinit(allocator);

        const out_t2 = try engine.runRequest(.{
            .prompt = t2_prompt,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_t2), .push_fn = Sink.push },
            .io = io,
        });
        _ = try ref_engine.runRequest(.{
            .prompt = t2_prompt,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_t2_ref), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(t1_decode_len, out_t2.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, sink_t2_ref.toks.items, sink_t2.toks.items);
        try testing.expectEqual(engine.session.pos, engine.active_tokens.items.len);
        try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

        // 4. Turn 2b: Diverge after Turn 1's decode-end -> MUST restore Turn 1's saved decode-end checkpoint!
        var t2b_prompt = try allocator.alloc(u32, t1_decode_len + 3);
        defer allocator.free(t2b_prompt);
        @memcpy(t2b_prompt[0..t1_decode_len], t1_decode_tokens);
        t2b_prompt[t1_decode_len + 0] = 91;
        t2b_prompt[t1_decode_len + 1] = 92;
        t2b_prompt[t1_decode_len + 2] = 93;

        var sink_t2b = Sink{ .alloc = allocator };
        defer sink_t2b.toks.deinit(allocator);
        const out_t2b = try engine.runRequest(.{
            .prompt = t2b_prompt,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_t2b), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(t1_decode_len, out_t2b.cached_prompt_tokens);
        try testing.expectEqual(engine.session.pos, engine.active_tokens.items.len);
        try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

        // 5. Turn 2c: Diverge right after Turn 1's prefill-end -> MUST hit protected prefill-end fallback slot!
        var t2c_prompt: [long_p.len + 3]u32 = undefined;
        @memcpy(t2c_prompt[0..long_p.len], &long_p);
        t2c_prompt[long_p.len + 0] = 101;
        t2c_prompt[long_p.len + 1] = 102;
        t2c_prompt[long_p.len + 2] = 103;

        var sink_t2c = Sink{ .alloc = allocator };
        defer sink_t2c.toks.deinit(allocator);
        const out_t2c = try engine.runRequest(.{
            .prompt = &t2c_prompt,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_t2c), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(long_p.len, out_t2c.cached_prompt_tokens);

        // 5b. Exact repeat (`long_p` again) -> MUST hit 100% (`cached_prompt_tokens == long_p.len`) with bit-exact output!
        var sink_repeat = Sink{ .alloc = allocator };
        defer sink_repeat.toks.deinit(allocator);
        const out_repeat = try engine.runRequest(.{
            .prompt = &long_p,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_repeat), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(long_p.len, out_repeat.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, sink_long_ref.toks.items, sink_repeat.toks.items);
        try testing.expectEqual(engine.session.pos, engine.active_tokens.items.len);
        try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

        // 5c. Tail-margin checkpoint (`>= 256` tokens): warm exact repeat (`280/280`) + "another question"
        //     differing only in the final 10 tokens -> MUST reuse tail checkpoint (`280 - 16 = 264` tokens)!
        var doc_q1: [280]u32 = undefined;
        for (&doc_q1, 0..) |*dst, i| dst.* = @intCast((i * 11 + 5) % 110);
        var doc_q2: [280]u32 = doc_q1;
        for (doc_q2[270..]) |*dst| dst.* = (dst.* + 17) % 110;

        var sink_q1 = Sink{ .alloc = allocator };
        defer sink_q1.toks.deinit(allocator);
        _ = try engine.runRequest(.{
            .prompt = &doc_q1,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_q1), .push_fn = Sink.push },
            .io = io,
        });

        var sink_q1_rep = Sink{ .alloc = allocator };
        defer sink_q1_rep.toks.deinit(allocator);
        const out_q1_rep = try engine.runRequest(.{
            .prompt = &doc_q1,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_q1_rep), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(doc_q1.len, out_q1_rep.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, sink_q1.toks.items, sink_q1_rep.toks.items);

        var sink_q2 = Sink{ .alloc = allocator };
        defer sink_q2.toks.deinit(allocator);
        var sink_q2_ref = Sink{ .alloc = allocator };
        defer sink_q2_ref.toks.deinit(allocator);
        const out_q2 = try engine.runRequest(.{
            .prompt = &doc_q2,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_q2), .push_fn = Sink.push },
            .io = io,
        });
        _ = try ref_engine.runRequest(.{
            .prompt = &doc_q2,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_q2_ref), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 264), out_q2.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, sink_q2_ref.toks.items, sink_q2.toks.items);
        try testing.expectEqual(engine.session.pos, engine.active_tokens.items.len);
        try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

        // 6. Speculative stop-token rollback (`stop_idx < accepted`):
        //    Seed SAM suffix drafter with exact greedy output of `p_stop` (`ignore_eos = true`),
        //    then re-run `p_stop` (exact-repeat hit with SAM hot!) with `eos_token_id = expected[stop_pos]`
        //    so SAM proposes all 7 tokens and hits stop at `di < accepted`. Verify ZERO post-stop overshoot!
        const p_stop = [_]u32{ 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24 };
        var sink_seed = Sink{ .alloc = allocator };
        defer sink_seed.toks.deinit(allocator);
        _ = try engine.runRequest(.{
            .prompt = &p_stop,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_seed), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 10), sink_seed.toks.items.len);

        // Pick the first index >= 2 whose token is distinct from earlier generated tokens as EOS.
        var stop_pos: usize = 3;
        while (stop_pos < 7) : (stop_pos += 1) {
            var dup = false;
            for (sink_seed.toks.items[0..stop_pos]) |prev| {
                if (prev == sink_seed.toks.items[stop_pos]) {
                    dup = true;
                    break;
                }
            }
            if (!dup) break;
        }
        const chosen_eos = sink_seed.toks.items[stop_pos];

        var sink_stop = Sink{ .alloc = allocator };
        defer sink_stop.toks.deinit(allocator);
        const out_stop = try engine.runRequest(.{
            .prompt = &p_stop,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .eos_token_id = chosen_eos,
            .ignore_eos = false,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_stop), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(p_stop.len, out_stop.cached_prompt_tokens);
        try testing.expectEqual(generation.StopReason.eos, out_stop.stop_reason);
        try testing.expectEqual(stop_pos, out_stop.tokens_emitted);
        try testing.expectEqualSlices(u32, sink_seed.toks.items[0..stop_pos], sink_stop.toks.items);
        // Active session MUST NOT overshoot past `chosen_eos`: length <= `p_stop.len + stop_pos + 1`!
        try testing.expect(engine.active_tokens.items.len <= p_stop.len + stop_pos + 1);
        try testing.expectEqual(engine.session.pos, engine.active_tokens.items.len);
        try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

        // Next turn extending `active_tokens` (including `chosen_eos` if committed) gets 100% live prefix reuse
        // and matches `ref_engine` token-for-token!
        const committed_len = engine.active_tokens.items.len;
        var p_after = try allocator.alloc(u32, committed_len + 3);
        defer allocator.free(p_after);
        @memcpy(p_after[0..committed_len], engine.active_tokens.items);
        p_after[committed_len + 0] = 55;
        p_after[committed_len + 1] = 56;
        p_after[committed_len + 2] = 57;

        var sink_after = Sink{ .alloc = allocator };
        defer sink_after.toks.deinit(allocator);
        var sink_after_ref = Sink{ .alloc = allocator };
        defer sink_after_ref.toks.deinit(allocator);

        const out_after = try engine.runRequest(.{
            .prompt = p_after,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_after), .push_fn = Sink.push },
            .io = io,
        });
        _ = try ref_engine.runRequest(.{
            .prompt = p_after,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_after_ref), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(committed_len, out_after.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, sink_after_ref.toks.items, sink_after.toks.items);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "SERVE-10: DFlash-2 ex-ante confidence K* (incl. K=0 early-exit), dynamic eff_dl parity, & balanced semantic prefill chunking" {
    const allocator = testing.allocator;
    const q4b = serve.q4_backend;
    const qwen38 = refract.qwen38;

    // 1. Ex-ante confidence & MoE-cost-aware K* selection (`selectOptimalVerifyK` / `selectOptimalVerifyKForContext`)
    try testing.expectEqual(@as(usize, 0), q4b.selectOptimalVerifyK(&.{}));
    try testing.expectEqual(@as(usize, 0), q4b.selectOptimalVerifyK(&.{ 0.20, 0.20, 0.20, 0.20 }));
    try testing.expectEqual(@as(usize, 0), q4b.selectOptimalVerifyK(&.{ 0.25, 0.20, 0.20 }));
    try testing.expectEqual(@as(usize, 0), q4b.selectOptimalVerifyK(&.{ std.math.nan(f32), 0.99 }));
    // With sunk T_draft=2.15 and true W2 M=1/M=2 (8.74/11.64 ms), p_0=0.30 beats M=1 early-exit!
    try testing.expectEqual(@as(usize, 1), q4b.selectOptimalVerifyK(&.{ 0.30, 0.20, 0.20 }));
    try testing.expectEqual(@as(usize, 1), q4b.selectOptimalVerifyK(&.{ 0.50, 0.20, 0.20, 0.20 }));
    // True W2 M=2->M=3 jump (+3.36 ms) keeps medium-low 2-slot confidence on fast M=2 instead of over-verifying M=3!
    try testing.expectEqual(@as(usize, 1), q4b.selectOptimalVerifyK(&.{ 0.60, 0.40, 0.10 }));
    try testing.expectEqual(@as(usize, 2), q4b.selectOptimalVerifyK(&.{ 0.95, 0.95, 0.15, 0.10, 0.10 }));
    // Medium-confidence long-context profile verifies K >= 3 instead of truncating at K=2
    try testing.expect(q4b.selectOptimalVerifyK(&.{ 0.70, 0.68, 0.65, 0.63, 0.63, 0.61, 0.60 }) >= 3);
    try testing.expect(q4b.selectOptimalVerifyKForContext(&.{ 0.70, 0.68, 0.65, 0.63, 0.63, 0.61, 0.60 }, 16384) >=
        q4b.selectOptimalVerifyKForContext(&.{ 0.70, 0.68, 0.65, 0.63, 0.63, 0.61, 0.60 }, 0));
    try testing.expectEqual(@as(usize, 7), q4b.selectOptimalVerifyK(&.{ 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95 }));
    try testing.expectEqual(@as(usize, 4), q4b.selectOptimalVerifyK(&.{ 0.99, 0.99, 0.99, 0.99 }));

    // 2. Adaptive `DFlash2VerifyKController` (`DRAFT_LIMIT_FLOOR=4`) + novel-streak skip (`NOVEL_SKIP_STEPS=2`)
    {
        var ctrl = q4b.DFlash2VerifyKController{};
        try testing.expectEqual(@as(usize, 4), ctrl.draftLimit(7));
        try testing.expect(!ctrl.shouldSkipDraft());
        // Single K*=0 early-exit stays at floor and does NOT skip yet
        ctrl.recordEarlyExit(7);
        try testing.expectEqual(@as(usize, 4), ctrl.draftLimit(7));
        try testing.expect(!ctrl.shouldSkipDraft());
        // Second consecutive K*=0 early-exit arms NOVEL_SKIP_STEPS (2) pure-M=1 skip steps
        ctrl.recordEarlyExit(7);
        try testing.expect(ctrl.shouldSkipDraft());
        try testing.expect(ctrl.shouldSkipDraft());
        try testing.expect(!ctrl.shouldSkipDraft());
        // A verified step with accepted=0 increments novel_miss_streak and re-arms skip steps
        ctrl.recordVerifiedStep(7, 1, 0, 7);
        try testing.expect(ctrl.shouldSkipDraft());
        try testing.expect(ctrl.shouldSkipDraft());
        try testing.expect(!ctrl.shouldSkipDraft());
        // Accepted burst resets novel_miss_streak and ramps draftLimit immediately to 7
        ctrl.recordVerifiedStep(7, 4, 4, 7);
        try testing.expectEqual(@as(usize, 7), ctrl.draftLimit(7));
        try testing.expect(!ctrl.shouldSkipDraft());
        try testing.expectEqual(@as(usize, 4), ctrl.draftLimit(4));
        try testing.expectEqual(@as(usize, 2), ctrl.draftLimit(2));
        try testing.expectEqual(@as(usize, 1), ctrl.draftLimit(1));
        try testing.expectEqual(@as(usize, 0), ctrl.draftLimit(0));

        // Periodic M=2 probe after EARLY_EXIT_PROBE_INTERVAL consecutive unprobed steps (even with draft skips!)
        var probe_ctrl = q4b.DFlash2VerifyKController{};
        const low_p = [_]f32{ 0.12, 0.12 };
        var skipped_steps: usize = 0;
        var probed_k: usize = 0;
        for (0..q4b.DFlash2VerifyKController.EARLY_EXIT_PROBE_INTERVAL + 1) |_| {
            if (probe_ctrl.shouldSkipDraft()) {
                skipped_steps += 1;
                continue;
            }
            const k = probe_ctrl.resolveVerifyK(&low_p, 2);
            if (k == 0) {
                probe_ctrl.recordEarlyExit(2);
            } else {
                probed_k = k;
            }
        }
        try testing.expectEqual(@as(usize, 2), skipped_steps);
        try testing.expectEqual(@as(usize, 1), probed_k);
        try testing.expectEqual(@as(usize, 0), probe_ctrl.resolveVerifyK(&low_p, 2));
    }

    // 3. Balanced prefill chunking eliminates tiny fragmented chunks across 4.3K / 8.2K / 10.4K / 16.3K
    {
        const cases = [_]struct { total: usize, max_chunk: usize, expect_chunks: usize, min_chunk: usize }{
            .{ .total = 4224, .max_chunk = 2048, .expect_chunks = 3, .min_chunk = 1408 },
            .{ .total = 10378, .max_chunk = 2048, .expect_chunks = 6, .min_chunk = 1674 },
            .{ .total = 10378, .max_chunk = 4096, .expect_chunks = 3, .min_chunk = 3402 },
            .{ .total = 10378, .max_chunk = 8192, .expect_chunks = 2, .min_chunk = 5130 },
            .{ .total = 16253, .max_chunk = 8192, .expect_chunks = 2, .min_chunk = 8125 },
            .{ .total = 8192, .max_chunk = 2048, .expect_chunks = 4, .min_chunk = 2048 },
            .{ .total = 8192, .max_chunk = 8192, .expect_chunks = 1, .min_chunk = 8192 },
        };
        for (cases) |tc| {
            var rem = tc.total;
            var n_chunks: usize = 0;
            var smallest: usize = std.math.maxInt(usize);
            while (rem > 0) {
                const take = q4b.nextBalancedChunkLen(rem, tc.max_chunk);
                try testing.expect(take > 0 and take <= tc.max_chunk and take <= rem);
                if (rem > take and tc.max_chunk >= 64) {
                    try testing.expectEqual(@as(usize, 0), take % 64);
                }
                if (take < smallest) smallest = take;
                rem -= take;
                n_chunks += 1;
            }
            try testing.expectEqual(tc.expect_chunks, n_chunks);
            try testing.expectEqual(tc.min_chunk, smallest);
        }
        // Zero-extra-chunk window split keeps pre-window chunks 100% async at chunk=2048,
        // while avoiding an extra chunk when max_chunk=4096 > ring_cap=2048 (10378 = 3x3459, not 4!).
        try testing.expect(q4b.shouldSplitAtDfWindow(4224, 2176, 2048));
        try testing.expect(q4b.shouldSplitAtDfWindow(10378, 8330, 2048));
        try testing.expect(!q4b.shouldSplitAtDfWindow(10378, 8330, 4096));
    }

    // 4. Semantic chat-boundary & tight fallback tail-split selection
    {
        const stops = [_]u32{ 248046, 248044 };
        // Multi-message prompt with penultimate `<|im_end|>` 85 tokens from end (beyond old 64-tok cap)
        // and final closing `<|im_end|>` 4 tokens from end -> must checkpoint at `N - 84`!
        const n_chat: usize = 512;
        const chat_prompt = try allocator.alloc(u32, n_chat);
        defer allocator.free(chat_prompt);
        for (chat_prompt, 0..) |*t, i| t.* = @intCast((i % 1000) + 10);
        chat_prompt[n_chat - 85] = 248046; // end of system/doc message
        chat_prompt[n_chat - 4] = 248046; // final user message closing <|im_end|>
        try testing.expectEqual(@as(?usize, n_chat - 84), q4b.computeTailSplitOffset(chat_prompt, &stops, 2048, 2048));

        // Single-message 10.4K prompt (no penultimate `<|im_end|>` in tail window) -> tight N - 40 margin
        const p_10k = try allocator.alloc(u32, 10418);
        defer allocator.free(p_10k);
        @memset(p_10k, 42);
        p_10k[10414] = 248046;
        try testing.expectEqual(@as(?usize, 10378), q4b.computeTailSplitOffset(p_10k, &stops, 2048, 2048));

        // 8248 tokens barely overflows 4*2048 or 1*8192 by 16 tokens -> snaps cleanly to 8192 (margin 56 <= 64)
        const p_8k = try allocator.alloc(u32, 8248);
        defer allocator.free(p_8k);
        @memset(p_8k, 42);
        try testing.expectEqual(@as(?usize, 8192), q4b.computeTailSplitOffset(p_8k, &stops, 2048, 2048));
        try testing.expectEqual(@as(?usize, 8192), q4b.computeTailSplitOffset(p_8k, &stops, 2048, 4096));
        try testing.expectEqual(@as(?usize, 8192), q4b.computeTailSplitOffset(p_8k, &stops, 2048, 8192));

        // Short prompt (< 256) skips tail split
        try testing.expectEqual(@as(?usize, null), q4b.computeTailSplitOffset(p_8k[0..200], &stops, 2048, 2048));
    }

    // 5. `runPairwisePathSelector` calibrated `slot_probs` (peaked vs flat)
    {
        var zeros_cb: [16 * 2]f32 = @splat(0.0);
        const cb = qwen38.dflash2.CodebookTable{ .f32 = .{ .data = &zeros_cb, .rows = 16, .cols = 2 } };
        const sel_h: [3 * 2]f32 = @splat(0.0);
        const ids = [_]u32{
            1, 2, 3, 4, // slot 0: peaked
            5, 6, 7, 8, // slot 1: flat
            9, 10, 11, 12, // slot 2: moderate
        };
        const vals = [_]f32{
            10.0, 0.0, 0.0, 0.0, // p_0 ≈ 0.99986
            1.0, 1.0, 1.0, 1.0, // p_1 = 0.25
            2.0, 1.0, 0.0, -1.0, // p_2 ≈ 0.6439
        };
        const res = try qwen38.dflash2.runPairwisePathSelector(
            allocator,
            0,
            3,
            4,
            2,
            &ids,
            &vals,
            &sel_h,
            &cb,
            &cb,
            null,
            null,
        );
        try testing.expectEqual(@as(usize, 3), res.len);
        try testing.expect(res.slot_probs[0] > 0.99);
        try testing.expect(@abs(res.slot_probs[1] - 0.25) < 1e-5);
        try testing.expect(res.slot_probs[2] > 0.60 and res.slot_probs[2] < 0.70);
        // High slot 0 followed by flat slot 1 -> optimal verify K* == 1 (M=2)!
        try testing.expectEqual(@as(usize, 1), q4b.selectOptimalVerifyK(res.slotProbs()));

        // Stochastic mode uses smooth overlap confidence rather than collapsing to raw `topk_probs[picked]`
        var rng = refract.generation.SplitMix64.init(42);
        const s_cfg = refract.generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 1.0,
        };
        const s_res = try qwen38.dflash2.runPairwisePathSelector(
            allocator,
            0,
            3,
            4,
            2,
            &ids,
            &vals,
            &sel_h,
            &cb,
            &cb,
            s_cfg,
            &rng,
        );
        try testing.expect(s_res.slot_probs[0] > 0.99);
        try testing.expectApproxEqAbs(@as(f32, 0.25), s_res.slot_probs[1], 1e-4);
        try testing.expect(q4b.selectOptimalVerifyK(s_res.slotProbs()) >= 1);
    }

    // 6. GPU `draftStepWithLimit` exact prefix parity across `eff_dl in {1, 2, 4, 7}` (0 leaks)
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var photon_k = try metal.PhotonKernelLib.init(&device);
        defer photon_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var i8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer i8_k.deinit();
        var df_k = try qwen38.dflash2.DFlash2KernelLib.init(&device);
        defer df_k.deinit();

        const df_cfg = qwen38.dflash2.DFlash2Config{
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .vocab_size = 128,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 32,
            .block_size = 8,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .selector_rank = 32,
            .selector_top_k = 8,
            .mask_token_id = 125,
            .target_layer_ids = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
            .num_target_taps = 2,
            .num_target_layers = 4,
        };
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0x5E10_BEEF);
        defer df_host.deinit();
        var df_w = try qwen38.dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &df_host, .f32, .private);
        defer df_w.deinit();
        var df_sess = try qwen38.dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_k,
            &q38_k,
            &i8_k,
            &df_k,
            &df_w,
            .{ .max_ctx_chunk = 32, .allocate_logits_buffer = true },
        );
        defer df_sess.deinit();

        const emb_host = try allocator.alloc(f32, df_cfg.vocab_size * df_cfg.hidden_size);
        defer allocator.free(emb_host);
        for (emb_host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.05;
        var emb_buf = try device.allocShared(emb_host.len * @sizeOf(f32));
        defer emb_buf.deinit();
        @memcpy(try emb_buf.asSliceMut(f32), emb_host);

        const target_shared = qwen38.dflash2.TargetSharedRef{
            .embed_tokens = .{ .f32 = metal.BufferSlice.whole(&emb_buf) },
            .lm_head = null,
        };

        const full = try df_sess.draftStep(7, target_shared, null, null);
        try testing.expectEqual(@as(usize, 7), full.len);
        for ([_]usize{ 1, 2, 4, 7 }) |lim| {
            const sub = try df_sess.draftStepWithLimit(7, target_shared, null, null, lim);
            try testing.expectEqual(lim, sub.len);
            try testing.expectEqualSlices(u32, full.slice()[0..lim], sub.slice());
            for (sub.slotProbs(), 0..) |p, j| {
                try testing.expect(std.math.isFinite(p) and p >= 0.0 and p <= 1.0);
                try testing.expect(@abs(p - full.slot_probs[j]) < 1e-5);
            }
        }

        // 7. Overlapped `ingestAndDraftStepWithLimit` exact parity vs sequential `ingestTargetContextGpu` + `draftStepWithLimit`
        var df_sess_ref = try qwen38.dflash2.DFlash2MetalSession.init(
            allocator,
            &device,
            &photon_k,
            &q38_k,
            &i8_k,
            &df_k,
            &df_w,
            .{ .max_ctx_chunk = 32, .allocate_logits_buffer = true },
        );
        defer df_sess_ref.deinit();

        const tap_n: usize = 6;
        const tap_elems = tap_n * df_cfg.fcInDim();
        var tap_buf = try device.allocShared(tap_elems * @sizeOf(f32));
        defer tap_buf.deinit();
        const tap_slice_mut = try tap_buf.asSliceMut(f32);
        for (tap_slice_mut, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 37)) - 18)) * 0.04;

        try df_sess_ref.ingestTargetContextGpu(metal.BufferSlice.whole(&tap_buf), tap_n, false);
        const ref_out = try df_sess_ref.draftStepWithLimit(11, target_shared, null, null, 7);
        const fused_out = try df_sess.ingestAndDraftStepWithLimit(
            metal.BufferSlice.whole(&tap_buf),
            tap_n,
            11,
            target_shared,
            null,
            null,
            7,
        );
        try testing.expectEqual(df_sess_ref.ctx_len, df_sess.ctx_len);
        try testing.expectEqualSlices(u32, ref_out.slice(), fused_out.slice());
        for (fused_out.slotProbs(), 0..) |p, j| {
            try testing.expect(@abs(p - ref_out.slot_probs[j]) < 1e-4);
        }

        // 8. Deferred tap stashing (`stashTargetContextGpu` + overlapped `ingestAndDraftStepWithLimit`)
        //    preserves exact chronological order and matches sequential `ingestTargetContextGpu` bit-for-bit!
        const row_bytes: u64 = @intCast(df_cfg.fcInDim() * @sizeOf(f32));
        try df_sess_ref.ingestTargetContextGpu(metal.BufferSlice.whole(&tap_buf), 3, false);
        const ref_stash_out = try df_sess_ref.draftStepWithLimit(13, target_shared, null, null, 7);

        try df_sess.stashTargetContextGpu(metal.BufferSlice.at(&tap_buf, 0), 1);
        try df_sess.stashTargetContextGpu(metal.BufferSlice.at(&tap_buf, row_bytes), 1);
        try testing.expectEqual(@as(usize, 2), df_sess.stashed_tap_count);
        const stashed_out = try df_sess.ingestAndDraftStepWithLimit(
            metal.BufferSlice.at(&tap_buf, 2 * row_bytes),
            1,
            13,
            target_shared,
            null,
            null,
            7,
        );
        try testing.expectEqual(@as(usize, 0), df_sess.stashed_tap_count);
        try testing.expectEqual(df_sess_ref.ctx_len, df_sess.ctx_len);
        try testing.expectEqualSlices(u32, ref_stash_out.slice(), stashed_out.slice());
        for (stashed_out.slotProbs(), 0..) |p, j| {
            try testing.expect(@abs(p - ref_stash_out.slot_probs[j]) < 1e-5);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

fn extractSseChatContent(allocator: std.mem.Allocator, raw_resp: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var lines = std.mem.splitScalar(u8, raw_resp, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const data = line["data: ".len..];
        if (std.mem.eql(u8, data, "[DONE]")) break;
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, data, .{});
        defer parsed.deinit();
        const choices = parsed.value.object.get("choices") orelse continue;
        if (choices != .array or choices.array.items.len == 0) continue;
        const delta = choices.array.items[0].object.get("delta") orelse continue;
        if (delta != .object) continue;
        if (delta.object.get("content")) |c| {
            if (c == .string) try out.appendSlice(allocator, c.string);
        }
    }
    return out.toOwnedSlice(allocator);
}

test "SERVE-11: Qwen4 live loopback 4-way concurrent HTTP/1.1 SSE continuous batching, mid-flight handover, & greedy parity (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        const qwen4 = refract.qwen4;
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
        var q4_cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
            .hidden_size = 256,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 1024,
            .bos_token_id = model.ByteTokenizer.BOS_ID,
            .eos_token_id = model.ByteTokenizer.EOS_ID,
            .stop_token_ids = .{ model.ByteTokenizer.EOS_ID, 0, 0, 0 },
            .stop_token_count = 1,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 4, 2, 2 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 16,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 8,
            .num_experts_per_tok = 2,
            .moe_intermediate_size = 256,
            .shared_expert_intermediate_size = 256,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = true,
            .ple_layer_idx = 1,
            .ple_embed_dim = 256,
            .ple_conv_kernel_size = 4,
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .ngram_vocab_size_base = 64,
            .ple_seed = 1234,
            .has_vision = false,
        };
        defer q4_cfg.deinit();

        var q4_host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, q4_cfg, 0x5E11_B47C);
        defer q4_host.deinit();

        const tmp_path = "zig-out/test-serve-q4-batch11.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &q4_host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var engine = try serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 384,
            .prefill_chunk = 384,
            .kv_precision = .i8,
            .draft_mode = .none,
            .use_wy64_prefill = false,
        });
        defer engine.destroy();

        const tok = model.Tokenizer.byteTokenizer();
        var srv = try serve.RefractServer.initQwen4(allocator, io, &device, engine, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "qwen4-batch-test",
            .max_context_tokens = 384,
            .kv_precision = .i8,
        });
        defer srv.deinit();

        try srv.startBackground();
        const port = srv.boundPort();
        try testing.expect(port > 0);

        const payloads = [4][]const u8{
            "{\"model\":\"qwen4-batch-test\",\"messages\":[{\"role\":\"user\",\"content\":\"Alpha short prompt\"}],\"max_tokens\":8,\"temperature\":0,\"stream\":true}",
            "{\"model\":\"qwen4-batch-test\",\"messages\":[{\"role\":\"user\",\"content\":\"Beta slightly longer prompt for sparse QSA\"}],\"max_tokens\":8,\"temperature\":0,\"stream\":true}",
            "{\"model\":\"qwen4-batch-test\",\"messages\":[{\"role\":\"user\",\"content\":\"Gamma third concurrent stream test\"}],\"max_tokens\":8,\"temperature\":0,\"stream\":true}",
            "{\"model\":\"qwen4-batch-test\",\"messages\":[{\"role\":\"user\",\"content\":\"Delta fourth heterogeneous length prompt\"}],\"max_tokens\":8,\"temperature\":0,\"stream\":true}",
        };

        // 1. Collect sequential single-stream greedy reference SSE outputs
        var ref_contents: [4][]u8 = undefined;
        var built_refs: usize = 0;
        defer {
            for (0..built_refs) |i| allocator.free(ref_contents[i]);
        }
        for (payloads, 0..) |pl, i| {
            const req = try std.fmt.allocPrint(
                allocator,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ pl.len, pl },
            );
            defer allocator.free(req);
            const resp = try sendRawHttpRequest(allocator, io, port, req);
            defer allocator.free(resp);
            try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
            try testing.expect(std.mem.indexOf(u8, resp, "data: [DONE]\n\n") != null);
            ref_contents[i] = try extractSseChatContent(allocator, resp);
            built_refs += 1;
        }

        // Remember warm single-stream prefix cache state before firing the concurrent burst!
        const prefix_slots_before = engine.statsSnapshot().cached_prefix_slots;
        try testing.expect(prefix_slots_before >= 1);

        // 2. Fire 4 simultaneous HTTP/1.1 SSE requests concurrently and verify 100% greedy parity!
        const ClientArg = struct {
            alloc: std.mem.Allocator,
            io: Io,
            port: u16,
            payload: []const u8,
            ok: bool = false,
            content: ?[]u8 = null,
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
                if (!std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK")) return;
                if (std.mem.indexOf(u8, resp, "text/event-stream") == null) return;
                if (std.mem.indexOf(u8, resp, "data: [DONE]\n\n") == null) return;
                arg.content = extractSseChatContent(arg.alloc, resp) catch return;
                arg.ok = true;
            }
        }.f;

        var args: [4]ClientArg = undefined;
        var threads: [4]std.Thread = undefined;
        for (0..4) |i| {
            args[i] = .{
                .alloc = allocator,
                .io = io,
                .port = port,
                .payload = payloads[i],
            };
        }
        defer {
            for (0..4) |i| {
                if (args[i].content) |c| allocator.free(c);
            }
        }
        for (0..4) |i| {
            threads[i] = try std.Thread.spawn(.{}, runClient, .{&args[i]});
        }
        for (0..4) |i| {
            threads[i].join();
        }
        for (0..4) |i| {
            try testing.expect(args[i].ok);
            try testing.expectEqualStrings(ref_contents[i], args[i].content.?);
        }

        // Main session prefix cache slots MUST remain intact after the concurrent batch!
        try testing.expectEqual(prefix_slots_before, engine.statsSnapshot().cached_prefix_slots);

        // 3. Verify seamless Mid-Flight Handover (`runRequestWithPeerWatch` -> `Qwen4ContinuousBatch`)
        srv.stop();
        {
            const Sink = struct {
                alloc: std.mem.Allocator,
                toks: std.ArrayList(u32) = .empty,
                fn push(ctx: *anyopaque, tk: u32, _: ?generation.TokenLogprob) anyerror!void {
                    const s: *@This() = @ptrCast(@alignCast(ctx));
                    try s.toks.append(s.alloc, tk);
                }
            };
            const p0 = [_]u32{ 10, 20, 30, 40, 50, 60, 70 };
            const p1 = [_]u32{ 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175, 185 };
            var cancel = std.atomic.Value(bool).init(false);
            var stop_srv = std.atomic.Value(bool).init(false);

            // Reference outputs via single-stream `runRequest`
            var ref_s0 = Sink{ .alloc = allocator };
            defer ref_s0.toks.deinit(allocator);
            var ref_s1 = Sink{ .alloc = allocator };
            defer ref_s1.toks.deinit(allocator);
            _ = try engine.runRequest(.{
                .prompt = &p0,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&ref_s0), .push_fn = Sink.push },
                .io = io,
            });
            _ = try engine.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&ref_s1), .push_fn = Sink.push },
                .io = io,
            });

            // Trigger immediate handover on step 1 by setting `peers = 1`
            var peers = std.atomic.Value(usize).init(1);
            var got_s0 = Sink{ .alloc = allocator };
            defer got_s0.toks.deinit(allocator);
            var got_s1 = Sink{ .alloc = allocator };
            defer got_s1.toks.deinit(allocator);

            const res0 = try engine.runRequestWithPeerWatch(.{
                .prompt = &p0,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&got_s0), .push_fn = Sink.push },
                .io = io,
            }, null, "", &peers);

            var ho = switch (res0) {
                .handed_over => |h| h,
                .completed => return error.TestUnexpectedResult,
            };
            try testing.expectEqual(@as(usize, 1), ho.emitted);

            var batch = serve.q4_backend.Qwen4ContinuousBatch.init(engine);
            defer batch.deinit();
            var tag0: u8 = 0;
            var tag1: u8 = 1;
            _ = try batch.adoptHandover(&ho, @ptrCast(&tag0));
            const s1_idx = try batch.admitRequest(.{
                .prompt = &p1,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&got_s1), .push_fn = Sink.push },
                .io = io,
            }, @ptrCast(&tag1));
            _ = try batch.stepPrefillChunk(s1_idx, 32);

            var fin_buf: [serve.q4_backend.MAX_BATCH_SLOTS]serve.q4_backend.BatchStepFinished = undefined;
            while (batch.active_count > 0) {
                _ = try batch.stepDecode(&fin_buf);
            }
            try testing.expectEqualSlices(u32, ref_s0.toks.items, got_s0.toks.items);
            try testing.expectEqualSlices(u32, ref_s1.toks.items, got_s1.toks.items);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "SERVE-MUSE-1: MuseServeEngine prefix cache (exact, sibling, multi-turn live), GPU RAM budget eviction, stochastic spec & 0 leaks" {
    const allocator = testing.allocator;
    const io = testing.io;
    const muse = refract.muse;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        const n_layers: usize = 4;
        const lts = try allocator.alloc(muse.LayerType, n_layers);
        const thetas = allocator.alloc(f32, n_layers) catch |err| {
            allocator.free(lts);
            return err;
        };
        for (0..n_layers) |li| {
            if (li == n_layers - 1) {
                lts[li] = .full_attention;
                thetas[li] = 0.0;
            } else {
                lts[li] = .sliding_attention;
                thetas[li] = 500_000.0;
            }
        }
        var cfg = muse.MuseConfig{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .intermediate_size = 512,
            .num_hidden_layers = n_layers,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .sliding_window = 16,
            .max_position_embeddings = 1024,
            .bos_token_id = 120,
            .eos_token_id = 121,
            .pad_token_id = 122,
            .stop_token_ids = .{ 121, 123, 0, 0 },
            .stop_token_count = 2,
            .layer_types = lts,
            .layer_rope_theta = thetas,
            .has_vision = false,
            .has_dflash2 = false,
        };
        defer cfg.deinit();

        var host = try muse.MuseHostWeights.initSynthetic(allocator, cfg, 0x15_5EED);
        defer host.deinit();

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try muse.rfrt_io.writeHostWeightsToRfrt(allocator, tmp.dir, io, "tiny_muse_serve.rfrt", &host);

        var engine = try serve.MuseServeEngine.create(allocator, &device, tmp.dir, io, "tiny_muse_serve.rfrt", .{
            .max_context_tokens = 1024,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .suffix,
            .draft_k = 7,
        });
        defer engine.destroy();

        const Sink = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            fn push(ctx: *anyopaque, tok: u32, _: ?generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
            }
        };

        var cancel = std.atomic.Value(bool).init(false);
        var stop_srv = std.atomic.Value(bool).init(false);

        // Prompt 1: 48 tokens (enough to trigger prefix cache >= 32)
        var p1: [48]u32 = undefined;
        for (&p1, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % 100);

        // 1. Cold run
        var s1 = Sink{ .alloc = allocator };
        defer s1.toks.deinit(allocator);
        const o1 = try engine.runRequest(.{
            .prompt = &p1,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&s1), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, 0), o1.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 8), o1.tokens_emitted);
        try testing.expect(engine.prefixCacheGpuBytes() > 0);
        try testing.expect(engine.hasExactPrefixCacheHit(&p1));

        // 2. Warm exact repeat -> 100% cached prompt tokens & bit-identical greedy output!
        var s2 = Sink{ .alloc = allocator };
        defer s2.toks.deinit(allocator);
        const o2 = try engine.runRequest(.{
            .prompt = &p1,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&s2), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        try testing.expectEqual(p1.len, o2.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, s1.toks.items, s2.toks.items);

        // 3. Multi-turn follow-up extending p1 + s1[0..7] -> live committed_tokens hit!
        var p_mt: [60]u32 = undefined;
        @memcpy(p_mt[0..p1.len], &p1);
        for (p1.len..p_mt.len) |i| p_mt[i] = @intCast((i * 11 + 5) % 100);
        var s_mt = Sink{ .alloc = allocator };
        defer s_mt.toks.deinit(allocator);
        const o_mt = try engine.runRequest(.{
            .prompt = &p_mt,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&s_mt), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        try testing.expect(o_mt.cached_prompt_tokens >= p1.len);

        // 4. Short-tail partial-prefix-hit -> warm-exact-hit determinism (both greedy & seeded stochastic):
        // shares 40/46 tokens with p1 (`len < cached + 32`), verifying prefill_end_slot is ALWAYS saved
        // so repeat gets an exact 46/46 hit and bit-identical trajectory (regression for chat-seed).
        var p_short_g: [46]u32 = undefined;
        @memcpy(p_short_g[0..40], p1[0..40]);
        for (40..p_short_g.len) |i| p_short_g[i] = @intCast(70 + (i % 5));
        var sg1 = Sink{ .alloc = allocator };
        defer sg1.toks.deinit(allocator);
        var sg2 = Sink{ .alloc = allocator };
        defer sg2.toks.deinit(allocator);
        const o_sg1 = try engine.runRequest(.{
            .prompt = &p_short_g,
            .max_new_tokens = 24,
            .sampling = .{ .mode = .greedy, .seed = 42 },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sg1), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        const o_sg2 = try engine.runRequest(.{
            .prompt = &p_short_g,
            .max_new_tokens = 24,
            .sampling = .{ .mode = .greedy, .seed = 42 },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sg2), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        try testing.expect(o_sg1.cached_prompt_tokens < p_short_g.len);
        try testing.expectEqual(p_short_g.len, o_sg2.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, sg1.toks.items, sg2.toks.items);

        // 4b. Seeded stochastic determinism across short-tail partial-hit -> warm-exact-hit (`len < cached + 32`)
        // Uses 10 uncached tokens (> small_m_limit=8 for d=256) so partial-hit solo (W8A8) and fresh batch (W8A8)
        // share the exact same W8A8 numeric path and remain bit-identical across solo, exact-hit, and batch slots.
        var p_seed: [50]u32 = undefined;
        @memcpy(p_seed[0..40], p1[0..40]);
        for (40..p_seed.len) |i| p_seed[i] = @intCast(50 + (i % 4));
        var st1 = Sink{ .alloc = allocator };
        defer st1.toks.deinit(allocator);
        var st2 = Sink{ .alloc = allocator };
        defer st2.toks.deinit(allocator);
        const samp = generation.SamplingConfig{ .mode = .stochastic, .temperature = 0.7, .top_p = 0.9, .seed = 0x1234 };
        const o_st1 = try engine.runRequest(.{
            .prompt = &p_seed,
            .max_new_tokens = 8,
            .sampling = samp,
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&st1), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        const o_st2 = try engine.runRequest(.{
            .prompt = &p_seed,
            .max_new_tokens = 8,
            .sampling = samp,
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&st2), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, 40), o_st1.cached_prompt_tokens);
        try testing.expectEqual(p_seed.len, o_st2.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 8), st1.toks.items.len);
        try testing.expectEqualSlices(u32, st1.toks.items, st2.toks.items);

        // 4b. Unseeded stochastic speculative decode (seed = 0) remains active and leak-free
        var st_unseeded = Sink{ .alloc = allocator };
        defer st_unseeded.toks.deinit(allocator);
        _ = try engine.runRequest(.{
            .prompt = &p1,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .stochastic, .temperature = 0.7, .top_p = 0.9, .seed = 0 },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&st_unseeded), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        try testing.expectEqual(@as(usize, 6), st_unseeded.toks.items.len);

        // 5. Prefix cache GPU RAM budget eviction (1M-context OOM safety)
        const one_slot_bytes = engine.prefixCacheGpuBytes() / @max(@as(u64, 1), engine.statsSnapshot().cached_prefix_slots);
        engine.max_prefix_cache_gpu_bytes = one_slot_bytes + one_slot_bytes / 2;
        var p_evict: [48]u32 = undefined;
        for (&p_evict, 0..) |*t, i| t.* = @intCast((i * 13 + 19) % 100);
        var s_ev = Sink{ .alloc = allocator };
        defer s_ev.toks.deinit(allocator);
        _ = try engine.runRequest(.{
            .prompt = &p_evict,
            .max_new_tokens = 2,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&s_ev), .push_fn = Sink.push },
            .io = io,
        }, &.{});
        try testing.expect(engine.prefix_evictions >= 1);
        try testing.expect(engine.prefixCacheGpuBytes() <= engine.max_prefix_cache_gpu_bytes);

        // 6. Continuous batching parity + exact prefix cache hit in admitRequest (#18) + cross-slot seeded determinism
        if (comptime serve.muse_backend.has_muse_batch_slots) {
            var batch = try serve.muse_backend.MuseContinuousBatch.init(engine);
            defer batch.deinit();
            var b0 = Sink{ .alloc = allocator };
            defer b0.toks.deinit(allocator);
            var b1 = Sink{ .alloc = allocator };
            defer b1.toks.deinit(allocator);
            var tag0: u8 = 0;
            var tag1: u8 = 1;
            // `p_evict` is currently cached in `prefix_slots` -> MUST hit exact prefix cache (0 prefill tokens!)
            try testing.expect(engine.hasExactPrefixCacheHit(&p_evict));
            _ = try batch.admitRequest(.{
                .prompt = &p1,
                .max_new_tokens = 8,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&b0), .push_fn = Sink.push },
                .io = io,
            }, @ptrCast(&tag0));
            _ = try batch.admitRequest(.{
                .prompt = &p_evict,
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&b1), .push_fn = Sink.push },
                .io = io,
            }, @ptrCast(&tag1));
            var fin_buf: [serve.muse_backend.MAX_BATCH_SLOTS]serve.q38p_backend.BatchStepFinished = undefined;
            var exact_batch_cached: usize = 0;
            while (batch.active_count > 0) {
                if (batch.nextPrefillingSlot() != null) {
                    const n_fin = try batch.stepPrefillBatch(128, &fin_buf);
                    for (fin_buf[0..n_fin]) |fin| {
                        if (fin.user_ctx == @as(*anyopaque, @ptrCast(&tag1))) {
                            exact_batch_cached = fin.outcome.cached_prompt_tokens;
                        }
                    }
                }
                if (batch.hasDecodingSlots()) {
                    const n_fin = try batch.stepDecode(&fin_buf);
                    for (fin_buf[0..n_fin]) |fin| {
                        if (fin.user_ctx == @as(*anyopaque, @ptrCast(&tag1))) {
                            exact_batch_cached = fin.outcome.cached_prompt_tokens;
                        }
                    }
                }
            }
            try testing.expectEqualSlices(u32, s1.toks.items, b0.toks.items);
            try testing.expectEqual(@as(usize, 4), b1.toks.items.len);
            try testing.expectEqual(p_evict.len, exact_batch_cached);
            try testing.expectEqualSlices(u32, s_ev.toks.items, b1.toks.items[0..2]);

            // Pure exact-hit burst (both slots exact cache hits -> 0 GPU prefill pass!)
            var be0 = Sink{ .alloc = allocator };
            defer be0.toks.deinit(allocator);
            var be1 = Sink{ .alloc = allocator };
            defer be1.toks.deinit(allocator);
            _ = try batch.admitRequest(.{
                .prompt = &p_evict,
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&be0), .push_fn = Sink.push },
                .io = io,
            }, @ptrCast(&tag0));
            _ = try batch.admitRequest(.{
                .prompt = &p_evict,
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&be1), .push_fn = Sink.push },
                .io = io,
            }, @ptrCast(&tag1));
            var be0_cached: usize = 0;
            var be1_cached: usize = 0;
            while (batch.active_count > 0) {
                if (batch.nextPrefillingSlot() != null) {
                    const n_fin = try batch.stepPrefillBatch(128, &fin_buf);
                    for (fin_buf[0..n_fin]) |fin| {
                        if (fin.user_ctx == @as(*anyopaque, @ptrCast(&tag0))) be0_cached = fin.outcome.cached_prompt_tokens;
                        if (fin.user_ctx == @as(*anyopaque, @ptrCast(&tag1))) be1_cached = fin.outcome.cached_prompt_tokens;
                    }
                }
                if (batch.hasDecodingSlots()) {
                    const n_fin = try batch.stepDecode(&fin_buf);
                    for (fin_buf[0..n_fin]) |fin| {
                        if (fin.user_ctx == @as(*anyopaque, @ptrCast(&tag0))) be0_cached = fin.outcome.cached_prompt_tokens;
                        if (fin.user_ctx == @as(*anyopaque, @ptrCast(&tag1))) be1_cached = fin.outcome.cached_prompt_tokens;
                    }
                }
            }
            try testing.expectEqual(p_evict.len, be0_cached);
            try testing.expectEqual(p_evict.len, be1_cached);
            try testing.expectEqualSlices(u32, b1.toks.items, be0.toks.items);
            try testing.expectEqualSlices(u32, b1.toks.items, be1.toks.items);

            // Cross-slot seeded stochastic determinism (slot 0 vs slot 1 vs solo st1)
            var bs0 = Sink{ .alloc = allocator };
            defer bs0.toks.deinit(allocator);
            var bs1 = Sink{ .alloc = allocator };
            defer bs1.toks.deinit(allocator);
            _ = try batch.admitRequest(.{
                .prompt = &p_seed,
                .max_new_tokens = 8,
                .sampling = samp,
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&bs0), .push_fn = Sink.push },
                .io = io,
            }, @ptrCast(&tag0));
            _ = try batch.admitRequest(.{
                .prompt = &p_seed,
                .max_new_tokens = 8,
                .sampling = samp,
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&bs1), .push_fn = Sink.push },
                .io = io,
            }, @ptrCast(&tag1));
            while (batch.active_count > 0) {
                if (batch.nextPrefillingSlot() != null) {
                    _ = try batch.stepPrefillBatch(128, &fin_buf);
                }
                if (batch.hasDecodingSlots()) {
                    _ = try batch.stepDecode(&fin_buf);
                }
            }
            try testing.expectEqualSlices(u32, st1.toks.items, bs0.toks.items);
            try testing.expectEqualSlices(u32, st1.toks.items, bs1.toks.items);

            // Greedy + penalties parity across solo GPU penalty verify path and continuous batching
            const pen_samp = generation.SamplingConfig{
                .mode = .greedy,
                .presence_penalty = 0.6,
                .frequency_penalty = 0.25,
                .repetition_penalty = 1.15,
            };
            var sp_solo = Sink{ .alloc = allocator };
            defer sp_solo.toks.deinit(allocator);
            const o_sp_solo = try engine.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 12,
                .sampling = pen_samp,
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sp_solo), .push_fn = Sink.push },
                .io = io,
            }, &.{});
            try testing.expectEqual(@as(usize, 12), o_sp_solo.tokens_emitted);

            var sp_batch = Sink{ .alloc = allocator };
            defer sp_batch.toks.deinit(allocator);
            _ = try batch.admitRequest(.{
                .prompt = &p1,
                .max_new_tokens = 12,
                .sampling = pen_samp,
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sp_batch), .push_fn = Sink.push },
                .io = io,
            }, @ptrCast(&tag0));
            while (batch.active_count > 0) {
                if (batch.nextPrefillingSlot() != null) {
                    _ = try batch.stepPrefillBatch(128, &fin_buf);
                }
                if (batch.hasDecodingSlots()) {
                    _ = try batch.stepDecode(&fin_buf);
                }
            }
            try testing.expectEqualSlices(u32, sp_solo.toks.items, sp_batch.toks.items);

            // Unseeded stochastic + penalties (exercises GPU Top-K + sum_exp + penalty verify path)
            var sp_stoch = Sink{ .alloc = allocator };
            defer sp_stoch.toks.deinit(allocator);
            const o_sp_stoch = try engine.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 12,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 0.9,
                    .top_p = 0.95,
                    .top_k = 32,
                    .presence_penalty = 0.5,
                    .repetition_penalty = 1.1,
                },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sp_stoch), .push_fn = Sink.push },
                .io = io,
            }, &.{});
            try testing.expectEqual(@as(usize, 12), o_sp_stoch.tokens_emitted);

            // Unseeded stochastic without penalties (exercises monotonic Top-K softcap skip fast path)
            var sp_stoch_nopen = Sink{ .alloc = allocator };
            defer sp_stoch_nopen.toks.deinit(allocator);
            const o_sp_nopen = try engine.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 12,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 1.0,
                    .top_p = 0.95,
                    .top_k = 32,
                },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sp_stoch_nopen), .push_fn = Sink.push },
                .io = io,
            }, &.{});
            try testing.expectEqual(@as(usize, 12), o_sp_nopen.tokens_emitted);

            // Verify SWA rollback slack (> 0 past sliding_window=4) + GuestScope isolation (0 cache clobber)
            engine.max_prefix_cache_gpu_bytes = 64 * 1024 * 1024;
            var p_long: [544]u32 = undefined;
            for (&p_long, 0..) |*t, i| t.* = @intCast((i * 13 + 7) % 100);
            var s_long = Sink{ .alloc = allocator };
            defer s_long.toks.deinit(allocator);
            const o_long = try engine.runRequest(.{
                .prompt = &p_long,
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_long), .push_fn = Sink.push },
                .io = io,
            }, &.{});
            try testing.expectEqual(@as(usize, 4), o_long.tokens_emitted);
            try testing.expect(engine.hasExactPrefixCacheHit(&p_long));

            // Disjoint short request must route to GuestScope without clobbering main `p_long` prefix!
            var p_guest: [48]u32 = undefined;
            for (&p_guest, 0..) |*t, i| t.* = @intCast(100 + (i % 15));
            var s_guest = Sink{ .alloc = allocator };
            defer s_guest.toks.deinit(allocator);
            const o_guest = try engine.runRequest(.{
                .prompt = &p_guest,
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_guest), .push_fn = Sink.push },
                .io = io,
            }, &.{});
            try testing.expectEqual(@as(usize, 4), o_guest.tokens_emitted);
            try testing.expectEqual(@as(u64, 1), engine.statsSnapshot().guest_requests_served);
            try testing.expect(engine.hasExactPrefixCacheHit(&p_long));
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "SERVE-12: Qwen4 MTP-N K=2..8 dynamic depth, ex-ante verify-K (greedy & stochastic TV-aware), & bounded early-exit probe" {
    const q4b = serve.q4_backend;

    // 1. Ex-ante cost-aware MTP verify width (`selectOptimalMtpVerifyK` / `selectOptimalMtpVerifyKForContext`)
    try testing.expectEqual(@as(usize, 0), q4b.selectOptimalMtpVerifyK(&.{}));
    try testing.expectEqual(@as(usize, 0), q4b.selectOptimalMtpVerifyK(&.{ 0.15, 0.15, 0.15 }));
    try testing.expectEqual(@as(usize, 0), q4b.selectOptimalMtpVerifyK(&.{ std.math.nan(f32), 0.99 }));
    try testing.expectEqual(@as(usize, 1), q4b.selectOptimalMtpVerifyK(&.{ 0.35, 0.20, 0.15 }));
    try testing.expectEqual(@as(usize, 2), q4b.selectOptimalMtpVerifyK(&.{ 0.90, 0.85, 0.12, 0.10 }));
    // Hot bursts ramp cleanly all the way to K=7..8
    try testing.expect(q4b.selectOptimalMtpVerifyK(&.{ 0.96, 0.95, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84 }) >= 7);
    // Long context (>= 16K) amortizes QSA overhead and never shrinks K* relative to short context
    const med = [_]f32{ 0.80, 0.78, 0.75, 0.72, 0.70, 0.68, 0.65, 0.62 };
    try testing.expect(q4b.selectOptimalMtpVerifyKForContext(&med, 32768) >= q4b.selectOptimalMtpVerifyKForContext(&med, 0));

    // 2. Dynamic `mtpDraftDepth` ramping across K=2..8 (fast +2 saturation boost, quick novel pullback)
    var ctrl = q4b.DFlash2VerifyKController{};
    try testing.expectEqual(@as(usize, 5), ctrl.mtpDraftDepth(8));
    ctrl.recordMtpVerifiedStep(5, 5, 8);
    try testing.expectEqual(@as(usize, 7), ctrl.mtpDraftDepth(8));
    ctrl.recordMtpVerifiedStep(7, 7, 8);
    try testing.expectEqual(@as(usize, 8), ctrl.mtpDraftDepth(8));
    try testing.expectEqual(@as(usize, 4), ctrl.mtpDraftDepth(4));
    try testing.expectEqual(@as(usize, 0), ctrl.mtpDraftDepth(0));
    // Sustained 0-accept / early-exit pulls depth down smoothly to floor K=2
    for (0..8) |_| ctrl.recordMtpEarlyExit();
    try testing.expectEqual(@as(usize, 2), ctrl.mtpDraftDepth(8));

    // 3. Greedy vs stochastic `resolveMtpVerifyKForContext` + bounded early-exit probe
    var g_ctrl = q4b.DFlash2VerifyKController{};
    const cold_p = [_]f32{ 0.12, 0.10, 0.08 };
    for (0..q4b.DFlash2VerifyKController.EARLY_EXIT_PROBE_INTERVAL) |_| {
        try testing.expectEqual(@as(usize, 0), g_ctrl.resolveMtpVerifyKForContext(&cold_p, 3, 0, false));
    }
    // Periodic K=1 probe prevents stalling in miscalibrated regimes
    try testing.expectEqual(@as(usize, 1), g_ctrl.resolveMtpVerifyKForContext(&cold_p, 3, 0, false));

    // Stochastic mode with moderate top1_p (0.30) and healthy empirical EMA keeps K >= 2 instead of false greedy truncation
    var s_ctrl = q4b.DFlash2VerifyKController{};
    const stoch_p = [_]f32{ 0.30, 0.28, 0.25, 0.22, 0.20 };
    try testing.expect(s_ctrl.resolveMtpVerifyKForContext(&stoch_p, 5, 0, true) >= 2);

    // 4. Nucleus-aware stochastic verify-K keeps tight nuclei (n_eff <= 6) wide and trims saturated wide nuclei (n_eff = 32)
    var ns_ctrl = q4b.DFlash2VerifyKController{};
    const tight_lens = [_]usize{ 2, 3, 2, 4, 3, 2 };
    const tight_probs = [_]f32{ 0.45, 0.40, 0.42, 0.38, 0.40, 0.44 };
    const wide_lens = [_]usize{ 32, 32, 32, 32, 32, 32 };
    const wide_probs = [_]f32{ 0.10, 0.08, 0.07, 0.06, 0.06, 0.05 };
    const k_tight = ns_ctrl.resolveMtpStochasticVerifyKForContext(&tight_probs, &tight_lens, 6, 0);
    const k_wide = ns_ctrl.resolveMtpStochasticVerifyKForContext(&wide_probs, &wide_lens, 6, 0);
    try testing.expect(k_tight >= 4);
    try testing.expect(k_wide >= 1 and k_wide < k_tight);

    // 5. Fast 1-pass `tryExtractTopPFromKnownSumExp` exact parity with `extractFilteredSupport` on >64-token spill row!
    {
        const allocator = testing.allocator;
        const vocab: usize = 4096;
        const logits = try allocator.alloc(f32, vocab);
        defer allocator.free(logits);
        // 120 tokens in the top band (~equal logits -> spills well past Top-64 at T=1.0, top_p=0.95)
        for (0..vocab) |i| {
            logits[i] = if (i < 120)
                10.0 - @as(f32, @floatFromInt(i)) * 0.015
            else
                -5.0 - @as(f32, @floatFromInt(i % 64)) * 0.05;
        }
        const cfg = generation.SamplingConfig{ .mode = .stochastic, .temperature = 1.0, .top_p = 0.95 };
        var max_v: f32 = -std.math.inf(f32);
        for (logits) |v| max_v = @max(max_v, v);
        var sum_e: f64 = 0.0;
        for (logits) |v| sum_e += @exp(@as(f64, @floatCast(v - max_v)));

        var ref_cands: std.ArrayList(generation.speculative.SparseProb) = .empty;
        defer ref_cands.deinit(allocator);
        try generation.speculative.extractFilteredSupport(allocator, logits, cfg, &ref_cands);
        try testing.expect(ref_cands.items.len > 64);

        var fast_cands: std.ArrayList(generation.speculative.SparseProb) = .empty;
        defer fast_cands.deinit(allocator);
        const ok = try generation.speculative.tryExtractTopPFromKnownSumExp(
            allocator,
            logits,
            max_v,
            0,
            @floatCast(sum_e),
            cfg,
            &fast_cands,
        );
        try testing.expect(ok);
        try testing.expectEqual(ref_cands.items.len, fast_cands.items.len);
        for (ref_cands.items, fast_cands.items) |rc, fc| {
            try testing.expectEqual(rc.idx, fc.idx);
            try testing.expect(@abs(rc.p - fc.p) <= 1e-6);
        }
    }
}

test "SERVE-API: /v1/responses (sync+stream+chaining), /v1/messages (sync+stream+count_tokens), and x-api-key auth" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var kernels = try metal.PhotonKernelLib.init(&device);
    defer kernels.deinit();
    var weights = try initTinyServeFixture(allocator, &device, 2);
    defer weights.deinit();

    const btok = model.Tokenizer.byteTokenizer();
    var srv = try serve.RefractServer.init(allocator, io, &device, &kernels, &weights, &btok, .{
        .host = "127.0.0.1",
        .port = 0,
        .model_id = "test-model",
        .max_concurrency = 2,
        .max_context_tokens = 256,
        .auth = .{ .api_key = "secret-key-42", .strict = true },
    });
    defer srv.deinit();
    try srv.startBackground();
    const port = srv.boundPort();

    // 1. Missing API key on /v1/messages returns Anthropic JSON 401
    {
        const raw = try sendRawHttpRequest(allocator, io, port, "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        defer allocator.free(raw);
        try testing.expect(std.mem.indexOf(u8, raw, "401 Unauthorized") != null);
        const body = try httpBodySlice(raw);
        try testing.expect(std.mem.indexOf(u8, body, "\"type\":\"error\"") != null);
        try testing.expect(std.mem.indexOf(u8, body, "\"type\":\"authentication_error\"") != null);
    }

    // 2. POST /v1/messages/count_tokens with x-api-key succeeds
    {
        const payload = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
        const req = try std.fmt.allocPrint(
            allocator,
            "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: secret-key-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ payload.len, payload },
        );
        defer allocator.free(req);
        const raw = try sendRawHttpRequest(allocator, io, port, req);
        defer allocator.free(raw);
        try testing.expect(std.mem.indexOf(u8, raw, "200 OK") != null);
        const body = try httpBodySlice(raw);
        try testing.expect(std.mem.indexOf(u8, body, "\"input_tokens\":") != null);
    }

    // 3. POST /v1/messages non-streaming with x-api-key returns Anthropic message JSON
    {
        const payload = "{\"model\":\"test-model\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const req = try std.fmt.allocPrint(
            allocator,
            "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: secret-key-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ payload.len, payload },
        );
        defer allocator.free(req);
        const raw = try sendRawHttpRequest(allocator, io, port, req);
        defer allocator.free(raw);
        try testing.expect(std.mem.indexOf(u8, raw, "200 OK") != null);
        const body = try httpBodySlice(raw);
        try testing.expect(std.mem.indexOf(u8, body, "\"type\":\"message\"") != null);
        try testing.expect(std.mem.indexOf(u8, body, "\"role\":\"assistant\"") != null);
    }

    // 4. POST /v1/messages streaming emits message_start and message_stop (no [DONE])
    {
        const payload = "{\"model\":\"test-model\",\"max_tokens\":4,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        const req = try std.fmt.allocPrint(
            allocator,
            "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: secret-key-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ payload.len, payload },
        );
        defer allocator.free(req);
        const raw = try sendRawHttpRequest(allocator, io, port, req);
        defer allocator.free(raw);
        try testing.expect(std.mem.indexOf(u8, raw, "200 OK") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "event: message_start") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "event: message_stop") != null);
        try testing.expect(std.mem.indexOf(u8, raw, "[DONE]") == null);
    }

    // 5. POST /v1/responses non-streaming + previous_response_id chaining + streaming
    {
        const payload1 = "{\"model\":\"test-model\",\"max_output_tokens\":4,\"input\":\"hello\",\"store\":true}";
        const req1 = try std.fmt.allocPrint(
            allocator,
            "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ payload1.len, payload1 },
        );
        defer allocator.free(req1);
        const raw1 = try sendRawHttpRequest(allocator, io, port, req1);
        defer allocator.free(raw1);
        try testing.expect(std.mem.indexOf(u8, raw1, "200 OK") != null);
        const body1 = try httpBodySlice(raw1);
        var parsed1 = try std.json.parseFromSlice(std.json.Value, allocator, body1, .{});
        defer parsed1.deinit();
        const resp_id = parsed1.value.object.get("id").?.string;
        try testing.expect(std.mem.startsWith(u8, resp_id, "resp_"));

        const payload2 = try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"test-model\",\"max_output_tokens\":4,\"stream\":true,\"previous_response_id\":\"{s}\",\"input\":\"follow-up\"}}",
            .{resp_id},
        );
        defer allocator.free(payload2);
        const req2 = try std.fmt.allocPrint(
            allocator,
            "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key-42\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ payload2.len, payload2 },
        );
        defer allocator.free(req2);
        const raw2 = try sendRawHttpRequest(allocator, io, port, req2);
        defer allocator.free(raw2);
        try testing.expect(std.mem.indexOf(u8, raw2, "200 OK") != null);
        try testing.expect(std.mem.indexOf(u8, raw2, "event: response.created") != null);
        try testing.expect(std.mem.indexOf(u8, raw2, "data: [DONE]") != null);
    }
}
