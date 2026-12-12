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

    // 2. `reasoning_effort: "none"` normalized to `"off"` (both top-level and `chat_template_kwargs`)
    {
        var p_top = try std.json.parseFromSlice(std.json.Value, allocator,
            \\{"reasoning_effort": "none"}
        , .{});
        defer p_top.deinit();
        const o_top = try serve.server.RefractServer.parseTemplateOptions(p_top.value.object);
        try testing.expectEqualStrings("off", o_top.reasoning_effort.?);

        var p_kw = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            \\{"chat_template_kwargs": {"reasoning_effort": "none", "preserve_thinking": true}}
        ,
            .{},
        );
        defer p_kw.deinit();
        const o_kw = try serve.server.RefractServer.parseTemplateOptions(p_kw.value.object);
        try testing.expectEqualStrings("off", o_kw.reasoning_effort.?);
        try testing.expectEqual(@as(?bool, true), o_kw.preserve_thinking);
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

    // 1. Unit-check pure-8-bit `adaptiveDFlash2VerifyK` across full K in 1..7 ramp
    try testing.expectEqual(@as(usize, 0), serve.q4_backend.adaptiveDFlash2VerifyK(5.0, 0));
    try testing.expectEqual(@as(usize, 1), serve.q4_backend.adaptiveDFlash2VerifyK(1.2, 7));
    try testing.expectEqual(@as(usize, 2), serve.q4_backend.adaptiveDFlash2VerifyK(1.8, 7));
    try testing.expectEqual(@as(usize, 2), serve.q4_backend.adaptiveDFlash2VerifyK(2.0, 7));
    try testing.expectEqual(@as(usize, 3), serve.q4_backend.adaptiveDFlash2VerifyK(2.4, 7));
    try testing.expectEqual(@as(usize, 4), serve.q4_backend.adaptiveDFlash2VerifyK(3.0, 7));
    try testing.expectEqual(@as(usize, 5), serve.q4_backend.adaptiveDFlash2VerifyK(3.8, 7));
    try testing.expectEqual(@as(usize, 6), serve.q4_backend.adaptiveDFlash2VerifyK(4.6, 7));
    try testing.expectEqual(@as(usize, 7), serve.q4_backend.adaptiveDFlash2VerifyK(5.2, 7));
    try testing.expectEqual(@as(usize, 3), serve.q4_backend.adaptiveDFlash2VerifyK(5.2, 3));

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
            .max_position_embeddings = 512,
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
            .max_context_tokens = 256,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .cascade,
            .draft_k = 7,
            .dflash2_dir = null,
            .use_wy64_prefill = false,
        });
        defer engine.destroy();

        var ref_engine = try serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 256,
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

        // 6. Speculative stop-token rollback (`stop_idx < accepted`):
        //    Seed SAM suffix drafter with exact greedy output of `p_stop` (`ignore_eos = true`),
        //    then re-run `p_stop` with `eos_token_id = expected[3]` so SAM proposes all 7 tokens
        //    and hits stop at `di = 2 < accepted = 7`. Verify ZERO post-stop overshoot!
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

        // Force clean prompt-prefix run (different prefix first) so `p_stop` runs fresh with SAM history hot!
        const p_reset = [_]u32{ 111, 112, 113, 114 };
        var sink_rst = Sink{ .alloc = allocator };
        defer sink_rst.toks.deinit(allocator);
        _ = try engine.runRequest(.{
            .prompt = &p_reset,
            .max_new_tokens = 1,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_rst), .push_fn = Sink.push },
            .io = io,
        });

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

test "SERVE-10: Qwen4 SAM + Confidence-Gated Multi-Step MTP (K=1..6) greedy & stochastic serve + decode-end prefix reuse (0 leaks)" {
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
            .vocab_size = 128,
            .hidden_size = 256,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 512,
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
            .ple_seed = 4321,
            .has_mtp = true,
            .mtp_num_hidden_layers = 1,
            .has_vision = false,
        };
        defer q4_cfg.deinit();

        var q4_host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, q4_cfg, 0x5E20_A101);
        defer q4_host.deinit();

        const tmp_path = "zig-out/test-serve-q4-mtp.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &q4_host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var engine = try serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 256,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .mtp,
            .draft_k = 6,
            .use_wy64_prefill = false,
        });
        defer engine.destroy();
        try testing.expect(engine.hasMtp());
        try testing.expect(!engine.hasDFlash2());

        var ref_engine = try serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 256,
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

        // 1. Greedy Turn 1: SAM + Multi-Step MTP matches `.none` token-for-token and saves decode-end checkpoint!
        var p1: [40]u32 = undefined;
        for (&p1, 0..) |*dst, i| dst.* = @intCast((i * 5 + 11) % 105);

        var sink1 = Sink{ .alloc = allocator };
        defer sink1.toks.deinit(allocator);
        var sink1_ref = Sink{ .alloc = allocator };
        defer sink1_ref.toks.deinit(allocator);

        const out1 = try engine.runRequest(.{
            .prompt = &p1,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink1), .push_fn = Sink.push },
            .io = io,
        });
        _ = try ref_engine.runRequest(.{
            .prompt = &p1,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink1_ref), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 12), out1.tokens_emitted);
        try testing.expectEqualSlices(u32, sink1_ref.toks.items, sink1.toks.items);
        try testing.expect(engine.statsSnapshot().total_spec_proposed > 0);
        try testing.expectEqual(engine.session.pos, engine.active_tokens.items.len);
        try testing.expectEqual(engine.session.pos, engine.session.mtp_pos + 1);
        try testing.expect(engine.statsSnapshot().cached_prefix_slots >= 2);

        const t1_decode_len = engine.active_tokens.items.len;
        const t1_decode_tokens = try allocator.dupe(u32, engine.active_tokens.items);
        defer allocator.free(t1_decode_tokens);

        // 2. Turn 2a: Exact prompt + output continuation -> 100% live reuse & greedy parity!
        var p2 = try allocator.alloc(u32, t1_decode_len + 4);
        defer allocator.free(p2);
        @memcpy(p2[0..t1_decode_len], t1_decode_tokens);
        p2[t1_decode_len + 0] = 61;
        p2[t1_decode_len + 1] = 62;
        p2[t1_decode_len + 2] = 63;
        p2[t1_decode_len + 3] = 64;

        var sink2 = Sink{ .alloc = allocator };
        defer sink2.toks.deinit(allocator);
        var sink2_ref = Sink{ .alloc = allocator };
        defer sink2_ref.toks.deinit(allocator);

        const out2 = try engine.runRequest(.{
            .prompt = p2,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink2), .push_fn = Sink.push },
            .io = io,
        });
        _ = try ref_engine.runRequest(.{
            .prompt = p2,
            .max_new_tokens = 10,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink2_ref), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(t1_decode_len, out2.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, sink2_ref.toks.items, sink2.toks.items);
        try testing.expectEqual(engine.session.pos, engine.session.mtp_pos + 1);

        // 3. Turn 2b: Diverge right after Turn-1 prompt -> restores prefill-end checkpoint (`saved_mtp_pos` + `saved_last_hyper`)!
        var p_branch = try allocator.alloc(u32, p1.len + 3);
        defer allocator.free(p_branch);
        @memcpy(p_branch[0..p1.len], &p1);
        p_branch[p1.len + 0] = 91;
        p_branch[p1.len + 1] = 92;
        p_branch[p1.len + 2] = 93;

        var sink_br = Sink{ .alloc = allocator };
        defer sink_br.toks.deinit(allocator);
        var sink_br_ref = Sink{ .alloc = allocator };
        defer sink_br_ref.toks.deinit(allocator);

        const out_br = try engine.runRequest(.{
            .prompt = p_branch,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_br), .push_fn = Sink.push },
            .io = io,
        });
        _ = try ref_engine.runRequest(.{
            .prompt = p_branch,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_br_ref), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(p1.len, out_br.cached_prompt_tokens);
        try testing.expectEqualSlices(u32, sink_br_ref.toks.items, sink_br.toks.items);
        try testing.expectEqual(engine.session.pos, engine.session.mtp_pos + 1);

        // 4. Stochastic Leviathan verification (`mtpDraftStepTopK` + `verifyDraftTokensTopK` + penalties + SAM) + decode-end reuse!
        const stoch_cfg = generation.SamplingConfig{
            .mode = .stochastic,
            .temperature = 0.7,
            .top_k = 16,
            .top_p = 0.95,
            .presence_penalty = 1.2,
            .repetition_penalty = 1.1,
            .seed = 0xCAFE_BEEF,
        };
        var sink_s1 = Sink{ .alloc = allocator };
        defer sink_s1.toks.deinit(allocator);
        const out_s1 = try engine.runRequest(.{
            .prompt = p2,
            .max_new_tokens = 12,
            .sampling = stoch_cfg,
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_s1), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 12), out_s1.tokens_emitted);
        for (sink_s1.toks.items) |tk| try testing.expect(tk < q4_cfg.vocab_size);
        try testing.expectEqual(engine.session.pos, engine.active_tokens.items.len);
        try testing.expectEqual(engine.session.pos, engine.session.mtp_pos + 1);

        const s1_len = engine.active_tokens.items.len;
        var p_s2 = try allocator.alloc(u32, s1_len + 3);
        defer allocator.free(p_s2);
        @memcpy(p_s2[0..s1_len], engine.active_tokens.items);
        p_s2[s1_len + 0] = 44;
        p_s2[s1_len + 1] = 45;
        p_s2[s1_len + 2] = 46;

        var sink_s2 = Sink{ .alloc = allocator };
        defer sink_s2.toks.deinit(allocator);
        const out_s2 = try engine.runRequest(.{
            .prompt = p_s2,
            .max_new_tokens = 8,
            .sampling = stoch_cfg,
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink_s2), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(s1_len, out_s2.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 8), out_s2.tokens_emitted);
        try testing.expectEqual(engine.session.pos, engine.session.mtp_pos + 1);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
