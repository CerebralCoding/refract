const std = @import("std");
const Io = std.Io;
const testing = std.testing;
const refract = @import("refract");

const cli = refract.cli;
const metal = refract.metal;
const model = refract.model;
const qwen38 = refract.qwen38;
const serve = refract.serve;

fn tinyServeQwen38Config(allocator: std.mem.Allocator) !qwen38.Qwen38Config {
    const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 2);
    return .{
        .allocator = allocator,
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 4, // [GDN, Full, GDN, Full]
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 512,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 16,
        .attn_output_gate = true,
        .rope_theta = 10_000.0,
        .partial_rotary_factor = 0.5,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 2,
        .layer_types = layers,
        .mtp_num_hidden_layers = 1,
    };
}

fn buildTinyQ38pFixtureFile(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    seed: u64,
) !void {
    const cfg = try tinyServeQwen38Config(allocator);
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, seed);
    defer host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 16,
        .coarse_chunk_size = 4,
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 8,
        .indexer_heads = 2,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(
        allocator,
        host.config.hidden_size,
        hcfg,
        seed ^ 0x5555_AAAA,
    );
    defer coarse_host.deinit();

    var mtp_host = try qwen38.MtpHostWeights.initSynthetic(allocator, &host.config, seed ^ 0xAAAA_5555);
    defer mtp_host.deinit();

    _ = try qwen38.saveHostToQ38p(allocator, io, out_path, &host, &coarse_host, &mtp_host, hcfg, .{
        .embed_f16 = true,
        .is_synthetic_fixture = true,
        .selected_coarse_layers = &.{1},
    });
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

fn postJsonRequest(
    allocator: std.mem.Allocator,
    io: Io,
    port: u16,
    path: []const u8,
    payload: []const u8,
) ![]u8 {
    const req = try std.fmt.allocPrint(
        allocator,
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ path, payload.len, payload },
    );
    defer allocator.free(req);
    return sendRawHttpRequest(allocator, io, port, req);
}

fn httpBodySlice(raw_resp: []const u8) ![]const u8 {
    const sep = std.mem.indexOf(u8, raw_resp, "\r\n\r\n") orelse return error.InvalidHttpResponse;
    return raw_resp[sep + 4 ..];
}

test "Q38P-SERVE-1: Live HTTP/1.1 Q38P server E2E (/health, /v1/models, /metrics, /v1/tokenize, chat stream=false/true+include_usage, logprobs, json_schema, zero leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;

    const fixture_path = "zig-out/test_q38p_serve_e2e.rfrt";
    try buildTinyQ38pFixtureFile(allocator, io, fixture_path, 0xCAFE_9101);
    defer Io.Dir.cwd().deleteFile(io, fixture_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
        .mode = .photon,
        .draft_mode = .none,
        .max_context_tokens = 256,
        .prefill_chunk_tokens = 16,
        .prefill_w8a8 = true,
        .kv_precision = .i8,
    });
    defer engine.deinit();
    try testing.expect(engine.totalGpuWeightBytes() > 0);

    const tok = model.Tokenizer.byteTokenizer();
    var srv = try serve.RefractServer.initQ38p(allocator, io, &device, engine, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .model_id = "qwen38-test-photon",
        .max_context_tokens = 256,
        .enable_metrics = true,
    });
    defer srv.deinit();

    try srv.startBackground();
    const port = srv.boundPort();
    try testing.expect(port > 0);

    // 1. GET /health & GET /v1/models return 200 OK with model ID.
    {
        const resp = try sendRawHttpRequest(allocator, io, port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
        try testing.expectEqualStrings("qwen38-test-photon", parsed.value.object.get("model").?.string);
    }
    {
        const resp = try sendRawHttpRequest(allocator, io, port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const data = parsed.value.object.get("data").?.array.items;
        try testing.expectEqual(@as(usize, 1), data.len);
        try testing.expectEqualStrings("qwen38-test-photon", data[0].object.get("id").?.string);
    }

    // 2. POST /v1/chat/completions (stream=false, with logprobs + top_logprobs) returns valid tokens + usage stats.
    {
        const payload =
            \\{"model":"qwen38-test-photon","messages":[{"role":"user","content":"Hello Qwen3.8!"}],"max_tokens":10,"temperature":0,"logprobs":true,"top_logprobs":2}
        ;
        const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", payload);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("chat.completion", parsed.value.object.get("object").?.string);
        try testing.expectEqualStrings("qwen38-test-photon", parsed.value.object.get("model").?.string);
        const usage = parsed.value.object.get("usage").?.object;
        try testing.expect(usage.get("prompt_tokens").?.integer > 0);
        try testing.expect(usage.get("completion_tokens").?.integer > 0);
        try testing.expectEqual(
            usage.get("prompt_tokens").?.integer + usage.get("completion_tokens").?.integer,
            usage.get("total_tokens").?.integer,
        );
        const choice0 = parsed.value.object.get("choices").?.array.items[0].object;
        try testing.expect(choice0.get("logprobs").? == .object);
    }

    // 3. POST /v1/chat/completions (stream=true with stream_options.include_usage=true).
    {
        const payload =
            \\{"model":"qwen38-test-photon","messages":[{"role":"user","content":"Stream Qwen3.8!"}],"max_tokens":8,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}
        ;
        const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", payload);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        try testing.expect(std.mem.indexOf(u8, resp, "text/event-stream") != null);
        try testing.expect(std.mem.indexOf(u8, resp, "chat.completion.chunk") != null);
        try testing.expect(std.mem.indexOf(u8, resp, "\"usage\":{\"prompt_tokens\":") != null);
        try testing.expect(std.mem.indexOf(u8, resp, "data: [DONE]\n\n") != null);
    }

    // 4. POST /v1/chat/completions with response_format: json_schema produces schema-valid JSON!
    {
        const payload =
            \\{"model":"qwen38-test-photon","messages":[{"role":"user","content":"Return structured status."}],
            \\"response_format":{"type":"json_schema","json_schema":{"name":"status_obj","schema":{
            \\"type":"object",
            \\"properties":{"status":{"type":"string","enum":["ok","err"]},"count":{"type":"integer"},"ready":{"type":"boolean"}},
            \\"required":["status","count","ready"],
            \\"additionalProperties":false
            \\}}},"max_tokens":96,"temperature":0}
        ;
        const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", payload);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const ch0 = parsed.value.object.get("choices").?.array.items[0].object;
        const content = ch0.get("message").?.object.get("content").?.string;

        var schema_out = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
        defer schema_out.deinit();
        try testing.expect(schema_out.value == .object);
        const sobj = schema_out.value.object;
        const st = sobj.get("status") orelse return error.MissingRequiredProp;
        try testing.expect(st == .string);
        try testing.expect(std.mem.eql(u8, st.string, "ok") or std.mem.eql(u8, st.string, "err"));
        try testing.expect(sobj.get("count").? == .integer);
        try testing.expect(sobj.get("ready").? == .bool);
        try testing.expectEqual(@as(usize, 3), sobj.count());
    }

    // 5. POST /v1/tokenize, /v1/detokenize, GET /metrics, and empty prompt -> 400.
    {
        const rtok = try postJsonRequest(allocator, io, port, "/v1/tokenize", "{\"text\":\"abc\"}");
        defer allocator.free(rtok);
        try testing.expect(std.mem.startsWith(u8, rtok, "HTTP/1.1 200 OK"));
        try testing.expect(std.mem.indexOf(u8, rtok, "\"count\":3") != null);

        const rempty = try postJsonRequest(allocator, io, port, "/v1/completions", "{\"prompt\":\"\",\"max_tokens\":4}");
        defer allocator.free(rempty);
        try testing.expect(std.mem.startsWith(u8, rempty, "HTTP/1.1 400"));

        const rmet = try sendRawHttpRequest(allocator, io, port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(rmet);
        try testing.expect(std.mem.startsWith(u8, rmet, "HTTP/1.1 200 OK"));
        try testing.expect(std.mem.indexOf(u8, rmet, "qwen38-test-photon") != null);
    }

    srv.stop();
}

test "Q38P-SERVE-2: Speculative --draft-mode suffix & mtp produce bit-identical tokens to --draft-mode none over HTTP (Hybrid PHOTON & Vanilla)" {
    const allocator = testing.allocator;
    const io = testing.io;

    const fixture_path = "zig-out/test_q38p_serve_spec.rfrt";
    try buildTinyQ38pFixtureFile(allocator, io, fixture_path, 0xCAFE_9202);
    defer Io.Dir.cwd().deleteFile(io, fixture_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const tok = model.Tokenizer.byteTokenizer();
    // Repetitive prompt encourages suffix matches while testing exact greedy equivalence.
    const chat_payload =
        \\{"model":"qwen38-spec","messages":[{"role":"user","content":"alpha beta gamma alpha beta gamma alpha beta gamma"}],"max_tokens":20,"temperature":0}
    ;

    inline for ([_]serve.Q38pMode{ .photon, .vanilla }) |qmode| {
        // Baseline: draft_mode = .none
        var baseline_content: []u8 = undefined;
        var baseline_comp_toks: i64 = 0;
        {
            var eng_none = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
                .mode = qmode,
                .draft_mode = .none,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_none.deinit();

            var srv_none = try serve.RefractServer.initQ38p(allocator, io, &device, eng_none, &tok, .{
                .host = "127.0.0.1",
                .port = 0,
                .model_id = "qwen38-spec",
                .max_context_tokens = 256,
            });
            defer srv_none.deinit();
            try srv_none.startBackground();

            const resp = try postJsonRequest(allocator, io, srv_none.boundPort(), "/v1/chat/completions", chat_payload);
            defer allocator.free(resp);
            try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
            const body = try httpBodySlice(resp);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
            defer parsed.deinit();
            const ch0 = parsed.value.object.get("choices").?.array.items[0].object;
            baseline_content = try allocator.dupe(u8, ch0.get("message").?.object.get("content").?.string);
            baseline_comp_toks = parsed.value.object.get("usage").?.object.get("completion_tokens").?.integer;

            srv_none.stop();
        }
        defer allocator.free(baseline_content);

        // Speculative modes: .suffix and .mtp MUST match baseline bit-identically!
        inline for ([_]qwen38.DraftMode{ .suffix, .mtp }) |dmode| {
            var eng_spec = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
                .mode = qmode,
                .draft_mode = dmode,
                .draft_k = 3,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_spec.deinit();

            var srv_spec = try serve.RefractServer.initQ38p(allocator, io, &device, eng_spec, &tok, .{
                .host = "127.0.0.1",
                .port = 0,
                .model_id = "qwen38-spec",
                .max_context_tokens = 256,
            });
            defer srv_spec.deinit();
            try srv_spec.startBackground();

            const resp = try postJsonRequest(allocator, io, srv_spec.boundPort(), "/v1/chat/completions", chat_payload);
            defer allocator.free(resp);
            try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
            const body = try httpBodySlice(resp);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
            defer parsed.deinit();
            const ch0 = parsed.value.object.get("choices").?.array.items[0].object;
            const spec_content = ch0.get("message").?.object.get("content").?.string;
            const spec_comp_toks = parsed.value.object.get("usage").?.object.get("completion_tokens").?.integer;

            try testing.expectEqual(baseline_comp_toks, spec_comp_toks);
            try testing.expectEqualStrings(baseline_content, spec_content);

            srv_spec.stop();
        }
    }
}

test "Q38P-SERVE-3: Mid-request cancellation, context-overflow 400, backpressure 503, and zero leaks" {
    const allocator = testing.allocator;
    const io = testing.io;

    const fixture_path = "zig-out/test_q38p_serve_cancel.rfrt";
    try buildTinyQ38pFixtureFile(allocator, io, fixture_path, 0xCAFE_9303);
    defer Io.Dir.cwd().deleteFile(io, fixture_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const tok = model.Tokenizer.byteTokenizer();

    // Part A: Context overflow -> 400 Bad Request + Mid-stream disconnect cancellation -> active_requests == 0.
    {
        var engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
            .mode = .photon,
            .draft_mode = .suffix,
            .max_context_tokens = 64,
            .prefill_chunk_tokens = 8,
        });
        defer engine.deinit();
        try testing.expect(engine.totalGpuWeightBytes() > 0);

        var srv = try serve.RefractServer.initQ38p(allocator, io, &device, engine, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "qwen38-cancel",
            .max_context_tokens = 64,
            .test_tick_delay_ms = 5,
        });
        defer srv.deinit();
        try srv.startBackground();
        const port = srv.boundPort();

        // 1. Prompt exceeding max_context_tokens (64) -> 400 Bad Request!
        const long_prompt = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"; // 96 bytes > 64 tokens
        const overflow_payload = try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"qwen38-cancel\",\"prompt\":\"{s}\",\"max_tokens\":8}}",
            .{long_prompt},
        );
        defer allocator.free(overflow_payload);
        const r400 = try postJsonRequest(allocator, io, port, "/v1/completions", overflow_payload);
        defer allocator.free(r400);
        try testing.expect(std.mem.startsWith(u8, r400, "HTTP/1.1 400"));

        // 2. Mid-request SSE disconnect cancellation.
        {
            const sse_payload =
                \\{"model":"qwen38-cancel","messages":[{"role":"user","content":"Cancel me mid-stream"}],"max_tokens":64,"stream":true}
            ;
            const req = try std.fmt.allocPrint(
                allocator,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ sse_payload.len, sse_payload },
            );
            defer allocator.free(req);

            const addr = try Io.net.IpAddress.parse("127.0.0.1", port);
            const stream = try addr.connect(io, .{ .mode = .stream, .protocol = .tcp });
            var wbuf: [1024]u8 = undefined;
            var sw = stream.writer(io, &wbuf);
            try sw.interface.writeAll(req);
            try sw.interface.flush();

            var rbuf: [512]u8 = undefined;
            var sr = stream.reader(io, &rbuf);
            var first_bytes: [64]u8 = undefined;
            const n_read = sr.interface.readSliceShort(&first_bytes) catch 0;
            try testing.expect(n_read > 0);

            // Abruptly disconnect client mid-stream.
            stream.close(io);
            io.sleep(.fromMilliseconds(80), .awake) catch {};
        }

        // Verify worker recovered cleanly and can serve a follow-up request with active_requests == 0!
        const follow_payload =
            \\{"model":"qwen38-cancel","messages":[{"role":"user","content":"Still alive?"}],"max_tokens":6}
        ;
        const r200 = try postJsonRequest(allocator, io, port, "/v1/chat/completions", follow_payload);
        defer allocator.free(r200);
        try testing.expect(std.mem.startsWith(u8, r200, "HTTP/1.1 200 OK"));

        const hresp = try sendRawHttpRequest(allocator, io, port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(hresp);
        const hbody = try httpBodySlice(hresp);
        var hp = try std.json.parseFromSlice(std.json.Value, allocator, hbody, .{});
        defer hp.deinit();
        try testing.expectEqual(@as(i64, 0), hp.value.object.get("active_requests").?.integer);

        srv.stop();
    }

    // Part B: Backpressure 503 Service Unavailable + Retry-After: 1 when queue is saturated.
    {
        var engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
            .mode = .photon,
            .draft_mode = .none,
            .max_context_tokens = 128,
            .prefill_chunk_tokens = 16,
        });
        defer engine.deinit();
        try testing.expect(engine.totalGpuWeightBytes() > 0);

        var srv = try serve.RefractServer.initQ38p(allocator, io, &device, engine, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "qwen38-bp",
            .max_concurrency = 1,
            .max_queued_requests = 0,
            .max_context_tokens = 128,
        });
        defer srv.deinit();
        try srv.startBackground();

        const payload = "{\"messages\":[{\"role\":\"user\",\"content\":\"trigger 503\"}],\"max_tokens\":4}";
        const r503 = try postJsonRequest(allocator, io, srv.boundPort(), "/v1/chat/completions", payload);
        defer allocator.free(r503);
        try testing.expect(std.mem.startsWith(u8, r503, "HTTP/1.1 503"));
        try testing.expect(std.mem.indexOf(u8, r503, "retry-after: 1") != null or std.mem.indexOf(u8, r503, "Retry-After: 1") != null);
        try testing.expect(std.mem.indexOf(u8, r503, "server_overloaded") != null);

        srv.stop();
    }
}

test "Q38P-SERVE-4: CLI parsing for Q38P serve flags and canonical RFRT v1 arch_tag auto-detection" {
    const io = testing.io;

    const cmd = try cli.parseArgs(&.{
        "serve",
        "--model",
        "qwen38.rfrt",
        "--tokenizer",
        "tokenizer.json",
        "--qwen38-mode",
        "vanilla",
        "--draft-mode",
        "cascade",
        "--dflash2-model",
        "dflash2-dir",
        "--prefill-w8a8",
        "--max-context",
        "262144",
    });
    switch (cmd) {
        .serve => |o| {
            try testing.expectEqualStrings("qwen38.rfrt", o.model_path);
            try testing.expectEqual(cli.Qwen38Mode.vanilla, o.qwen38_mode);
            try testing.expectEqual(cli.Qwen38DraftMode.cascade, o.draft_mode);
            try testing.expectEqualStrings("dflash2-dir", o.dflash2_model_path.?);
            try testing.expect(o.prefill_w8a8);
            try testing.expectEqual(@as(usize, 262144), o.max_context_tokens);
            try testing.expect(o.max_context_explicit);
        },
        else => return error.UnexpectedCommand,
    }

    // Default serve flags: prefill_w8a8 is true, qwen38_mode is photon, draft_mode is none.
    const def_cmd = try cli.parseArgs(&.{ "serve", "--model", "model.rfrt" });
    switch (def_cmd) {
        .serve => |o| {
            try testing.expectEqual(cli.Qwen38Mode.photon, o.qwen38_mode);
            try testing.expectEqual(cli.Qwen38DraftMode.none, o.draft_mode);
            try testing.expect(o.prefill_w8a8);
            try testing.expect(!o.max_context_explicit);
        },
        else => return error.UnexpectedCommand,
    }

    // Reject invalid --qwen38-mode and --draft-mode values.
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--qwen38-mode", "bogus" }));
    try testing.expectError(error.InvalidArgument, cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--draft-mode", "bogus" }));

    // Strict canonical RFRT v1 arch_tag detection (even without .rfrt extension); obsolete "Q38P" magic is rejected!
    const q38_rfrt_bin = "zig-out/test_magic_qwen38_rfrt.bin";
    const dense_rfrt_bin = "zig-out/test_magic_dense_rfrt.bin";
    const bad_q38p_bin = "zig-out/test_magic_bad_q38p.bin";
    defer Io.Dir.cwd().deleteFile(io, q38_rfrt_bin) catch {};
    defer Io.Dir.cwd().deleteFile(io, dense_rfrt_bin) catch {};
    defer Io.Dir.cwd().deleteFile(io, bad_q38p_bin) catch {};
    {
        var hdr: [model.FIXED_HEADER_SIZE]u8 = @splat(0);
        @memcpy(hdr[0..4], &model.MAGIC);
        std.mem.writeInt(u32, hdr[4..8], model.FORMAT_VERSION, .little);
        @memcpy(hdr[16 .. 16 + model.ARCH_TAG_QWEN38_HYBRID.len], model.ARCH_TAG_QWEN38_HYBRID);
        const f = try Io.Dir.cwd().createFile(io, q38_rfrt_bin, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, &hdr, 0);
    }
    {
        var hdr: [model.FIXED_HEADER_SIZE]u8 = @splat(0);
        @memcpy(hdr[0..4], &model.MAGIC);
        std.mem.writeInt(u32, hdr[4..8], model.FORMAT_VERSION, .little);
        @memcpy(hdr[16 .. 16 + model.ARCH_TAG.len], model.ARCH_TAG);
        const f = try Io.Dir.cwd().createFile(io, dense_rfrt_bin, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, &hdr, 0);
    }
    {
        const f = try Io.Dir.cwd().createFile(io, bad_q38p_bin, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, "Q38P\x00\x01\x00\x00", 0);
    }
    try testing.expect(cli.isQ38pCheckpoint(io, q38_rfrt_bin));
    try testing.expect(!cli.isQ38pCheckpoint(io, dense_rfrt_bin));
    try testing.expect(!cli.isQ38pCheckpoint(io, bad_q38p_bin));
    try testing.expect(!cli.isQ38pCheckpoint(io, "nonexistent_model.rfrt"));
}

test "Q38P-SERVE-5: Q38pServeEngine.initFromPath post-load error cleanup has zero double-frees and zero GPU leaks" {
    const allocator = testing.allocator;
    const io = testing.io;

    const fixture_path = "zig-out/test_q38p_serve_init_err.rfrt";
    try buildTinyQ38pFixtureFile(allocator, io, fixture_path, 0xCAFE_9505);
    defer Io.Dir.cwd().deleteFile(io, fixture_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    // 1. Post-load error: draft_mode=.dflash2 with dflash2_dir=null must unwind cleanly with 0 leaks.
    try testing.expectError(
        error.InvalidConfig,
        serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
            .mode = .photon,
            .draft_mode = .dflash2,
            .dflash2_dir = null,
            .max_context_tokens = 128,
            .prefill_chunk_tokens = 16,
        }),
    );
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);

    // 2. Post-load error after DFlash2KernelLib init: nonexistent dflash2_dir must unwind cleanly with 0 leaks.
    const missing_res = serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
        .mode = .photon,
        .draft_mode = .cascade,
        .dflash2_dir = "zig-out/does_not_exist_dflash2_dir",
        .max_context_tokens = 128,
        .prefill_chunk_tokens = 16,
    });
    try testing.expect(std.meta.isError(missing_res));
    try testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count);
}

fn buildTinyQ38pFixtureWithMaxPos(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    seed: u64,
    max_pos: usize,
) !void {
    var cfg = try tinyServeQwen38Config(allocator);
    cfg.max_position_embeddings = max_pos;
    var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, seed);
    defer host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 16,
        .coarse_chunk_size = 4,
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 8,
        .indexer_heads = 2,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(
        allocator,
        host.config.hidden_size,
        hcfg,
        seed ^ 0x5555_AAAA,
    );
    defer coarse_host.deinit();

    var mtp_host = try qwen38.MtpHostWeights.initSynthetic(allocator, &host.config, seed ^ 0xAAAA_5555);
    defer mtp_host.deinit();

    _ = try qwen38.saveHostToQ38p(allocator, io, out_path, &host, &coarse_host, &mtp_host, hcfg, .{
        .embed_f16 = true,
        .is_synthetic_fixture = true,
        .selected_coarse_layers = &.{1},
    });
}

const TokenCollector = struct {
    allocator: std.mem.Allocator,
    tokens: std.ArrayList(u32) = .empty,

    fn deinit(self: *TokenCollector) void {
        self.tokens.deinit(self.allocator);
    }

    fn emitter(self: *TokenCollector) serve.q38p_backend.TokenEmitter {
        return .{
            .ctx = @ptrCast(self),
            .push_fn = pushCb,
        };
    }

    fn pushCb(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
        const self: *TokenCollector = @ptrCast(@alignCast(ctx));
        try self.tokens.append(self.allocator, tok);
    }
};

test "K3-2: /v1/models context_length & max_model_len metadata + OpenAI context_length_exceeded error code and phrasing" {
    const allocator = testing.allocator;
    const io = testing.io;

    const fixture_path = "zig-out/test_k3_2_models_ctx.rfrt";
    try buildTinyQ38pFixtureFile(allocator, io, fixture_path, 0xCAFE_3201);
    defer Io.Dir.cwd().deleteFile(io, fixture_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
        .mode = .photon,
        .draft_mode = .none,
        .max_context_tokens = 64,
        .prefill_chunk_tokens = 16,
    });
    defer engine.deinit();

    const tok = model.Tokenizer.byteTokenizer();
    var srv = try serve.RefractServer.initQ38p(allocator, io, &device, engine, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .model_id = "qwen38-k3-ctx",
        .max_context_tokens = 64,
    });
    defer srv.deinit();
    try srv.startBackground();
    const port = srv.boundPort();

    // 1. `/v1/models` exposes `context_length` and `max_model_len` equal to 64.
    {
        const resp = try sendRawHttpRequest(allocator, io, port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const entry = parsed.value.object.get("data").?.array.items[0].object;
        try testing.expectEqual(@as(i64, 64), entry.get("context_length").?.integer);
        try testing.expectEqual(@as(i64, 64), entry.get("max_model_len").?.integer);
    }

    // 2. `/v1/completions` overflow -> HTTP 400 with OpenAI `context_length_exceeded` + exact phrasing.
    {
        const over_prompt = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"; // 80 bytes > 64
        const payload = try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"qwen38-k3-ctx\",\"prompt\":\"{s}\",\"max_tokens\":8}}",
            .{over_prompt},
        );
        defer allocator.free(payload);
        const resp = try postJsonRequest(allocator, io, port, "/v1/completions", payload);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const err_obj = parsed.value.object.get("error").?.object;
        try testing.expectEqualStrings("context_length_exceeded", err_obj.get("code").?.string);
        try testing.expectEqualStrings("invalid_request_error", err_obj.get("type").?.string);
        try testing.expectEqualStrings(
            "This model's maximum context length is 64 tokens. However, your messages resulted in 80 tokens.",
            err_obj.get("message").?.string,
        );
    }

    // 3. `/v1/chat/completions` overflow -> HTTP 400 with OpenAI `context_length_exceeded` + exact phrasing.
    {
        const over_msg = "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz";
        const payload = try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"qwen38-k3-ctx\",\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}],\"max_tokens\":8}}",
            .{over_msg},
        );
        defer allocator.free(payload);
        const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", payload);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const err_obj = parsed.value.object.get("error").?.object;
        try testing.expectEqualStrings("context_length_exceeded", err_obj.get("code").?.string);
        const msg = err_obj.get("message").?.string;
        try testing.expect(std.mem.startsWith(u8, msg, "This model's maximum context length is 64 tokens. However, your messages resulted in "));
        try testing.expect(std.mem.endsWith(u8, msg, " tokens."));
    }

    srv.stop();
}

test "K3-3: Q38P GuestScope preserves hot 600-token main session across disjoint 32-token guest probes (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;

    const fixture_path = "zig-out/test_k3_3_guest_scope.rfrt";
    try buildTinyQ38pFixtureWithMaxPos(allocator, io, fixture_path, 0xCAFE_3303, 1024);
    defer Io.Dir.cwd().deleteFile(io, fixture_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var cancel_flag = std.atomic.Value(bool).init(false);
    var stop_flag = std.atomic.Value(bool).init(false);

    // Prepare 600-token main prompt, disjoint 32-token guest prompt, and 616-token follow-up extending main prompt.
    var main_prompt: [600]u32 = undefined;
    for (&main_prompt, 0..) |*slot, i| {
        slot.* = @intCast(32 + (i % 64)); // bytes 32..95
    }
    var guest_prompt: [32]u32 = undefined;
    for (&guest_prompt, 0..) |*slot, i| {
        slot.* = @intCast(120 + (i % 20)); // completely disjoint first token (120 != 32)
    }

    inline for ([_]serve.Q38pMode{ .photon, .vanilla }) |qmode| {
        var engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
            .mode = qmode,
            .draft_mode = .none,
            .max_context_tokens = 1024,
            .prefill_chunk_tokens = 64,
        });
        defer engine.deinit();

        // Turn 1: Prefill 600-token main prompt and generate 4 tokens.
        var c1 = TokenCollector{ .allocator = allocator };
        defer c1.deinit();
        const o1 = try engine.runRequest(.{
            .prompt = &main_prompt,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = c1.emitter(),
        });
        try testing.expect(!o1.used_guest_scope);
        try testing.expectEqual(@as(usize, 0), o1.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 4), o1.tokens_emitted);

        // Turn 2: Disjoint 32-token guest probe -> runs in ephemeral GuestScope without evicting main session!
        var c_guest = TokenCollector{ .allocator = allocator };
        defer c_guest.deinit();
        const o_guest = try engine.runRequest(.{
            .prompt = &guest_prompt,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = c_guest.emitter(),
        });
        try testing.expect(o_guest.used_guest_scope);
        try testing.expectEqual(@as(usize, 0), o_guest.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 6), o_guest.tokens_emitted);
        try testing.expectEqual(@as(u64, 1), engine.statsSnapshot().guest_requests_served);

        // Turn 3: Follow-up extending the exact committed main prefix (600 prompt + 3 committed decode tokens + new user tail).
        const committed_prefix = try allocator.dupe(u32, engine.committed_tokens.items);
        defer allocator.free(committed_prefix);
        try testing.expect(committed_prefix.len >= 600);

        var followup_prompt: std.ArrayList(u32) = .empty;
        defer followup_prompt.deinit(allocator);
        try followup_prompt.appendSlice(allocator, committed_prefix);
        try followup_prompt.appendSlice(allocator, &.{ 65, 66, 67, 68, 69, 70 });

        var c3 = TokenCollector{ .allocator = allocator };
        defer c3.deinit();
        const o3 = try engine.runRequest(.{
            .prompt = followup_prompt.items,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = c3.emitter(),
        });
        try testing.expect(!o3.used_guest_scope);
        try testing.expect(o3.cached_prompt_tokens >= 600);
        try testing.expectEqual(@as(usize, 4), o3.tokens_emitted);
    }
}

test "K3-4b: Opt-in ThinkBudget cleanly force-injects </think>\\n and continues final answer over HTTP" {
    const allocator = testing.allocator;
    const io = testing.io;

    const fixture_path = "zig-out/test_k3_4_think_budget.rfrt";
    try buildTinyQ38pFixtureFile(allocator, io, fixture_path, 0xCAFE_3404);
    defer Io.Dir.cwd().deleteFile(io, fixture_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
        .mode = .photon,
        .draft_mode = .none,
        .max_context_tokens = 256,
        .prefill_chunk_tokens = 16,
    });
    defer engine.deinit();

    const tok = model.Tokenizer.byteTokenizer();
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

    var srv = try serve.RefractServer.initQ38p(allocator, io, &device, engine, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .model_id = "qwen38-think-budget",
        .max_context_tokens = 256,
        .chat_template = &chat_tmpl,
    });
    defer srv.deinit();
    try srv.startBackground();
    const port = srv.boundPort();

    // 1. Direct engine check: `ThinkBudgetConfig` forces `</think>\n` after 5 thinking tokens and keeps generating!
    {
        const close_seq = try tok.encode(allocator, "</think>\n");
        defer allocator.free(close_seq);
        var cancel_flag = std.atomic.Value(bool).init(false);
        var stop_flag = std.atomic.Value(bool).init(false);
        var col = TokenCollector{ .allocator = allocator };
        defer col.deinit();

        const prompt = try tok.encode(allocator, "Question: 2+2? <think>\n");
        defer allocator.free(prompt);
        const out = try engine.runRequest(.{
            .prompt = prompt,
            .max_new_tokens = 24,
            .sampling = .{ .mode = .greedy },
            .think_budget = .{
                .max_thinking_tokens = 5,
                .prompt_opened_think = true,
                .close_tokens = close_seq,
            },
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = col.emitter(),
        });
        try testing.expect(out.think_budget_forced_close);
        try testing.expectEqual(@as(usize, 24), col.tokens.items.len);
        // Tokens [5 .. 5 + close_seq.len] MUST be the exact injected `</think>\n` sequence,
        // followed by 10 post-think answer tokens!
        try testing.expectEqualSlices(u32, close_seq, col.tokens.items[5 .. 5 + close_seq.len]);
    }

    // 2. HTTP `/v1/chat/completions` with `enable_thinking: true` + `thinking_budget_tokens: 4` ->
    //    emits BOTH `reasoning_content` AND post-`</think>` visible `content`!
    {
        const payload =
            \\{"model":"qwen38-think-budget","messages":[{"role":"user","content":"Solve 2+2"}],"enable_thinking":true,"thinking_budget_tokens":4,"max_tokens":28,"temperature":0}
        ;
        const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", payload);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
        const body = try httpBodySlice(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
        defer parsed.deinit();
        const msg = parsed.value.object.get("choices").?.array.items[0].object.get("message").?.object;
        const reasoning = msg.get("reasoning_content").?.string;
        const content = msg.get("content").?.string;
        try testing.expect(reasoning.len > 0);
        try testing.expect(content.len > 0);
    }

    // 3. Invalid negative `thinking_budget_tokens` -> HTTP 400 Bad Request.
    {
        const bad_payload =
            \\{"model":"qwen38-think-budget","messages":[{"role":"user","content":"hi"}],"thinking_budget_tokens":-5}
        ;
        const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", bad_payload);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400"));
    }

    srv.stop();
}

test "K3-5b: Speculative verify WITH active repetition_penalty=1.15 & presence_penalty=0.5 is 100% bit-identical to draft_mode=.none" {
    const allocator = testing.allocator;
    const io = testing.io;

    const fixture_path = "zig-out/test_k3_5_spec_penalties.rfrt";
    try buildTinyQ38pFixtureFile(allocator, io, fixture_path, 0xCAFE_3505);
    defer Io.Dir.cwd().deleteFile(io, fixture_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var cancel_flag = std.atomic.Value(bool).init(false);
    var stop_flag = std.atomic.Value(bool).init(false);

    // Repetitive prompt encourages suffix hits while testing penalized greedy parity across suffix & mtp.
    const tok = model.Tokenizer.byteTokenizer();
    const prompt = try tok.encode(allocator, "alpha beta gamma alpha beta gamma alpha beta gamma alpha beta");
    defer allocator.free(prompt);

    const pen_sampling = refract.generation.SamplingConfig{
        .mode = .greedy,
        .repetition_penalty = 1.15,
        .presence_penalty = 0.5,
        .frequency_penalty = 0.1,
    };

    inline for ([_]serve.Q38pMode{ .photon, .vanilla }) |qmode| {
        // Baseline: draft_mode = .none
        var base_col = TokenCollector{ .allocator = allocator };
        defer base_col.deinit();
        {
            var eng_none = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
                .mode = qmode,
                .draft_mode = .none,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
            });
            defer eng_none.deinit();

            const out_base = try eng_none.runRequest(.{
                .prompt = prompt,
                .max_new_tokens = 24,
                .sampling = pen_sampling,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = base_col.emitter(),
            });
            try testing.expectEqual(@as(usize, 24), out_base.tokens_emitted);
        }

        // Speculative modes `.suffix` and `.mtp` MUST run speculatively and match baseline 100% bit-identically!
        inline for ([_]qwen38.DraftMode{ .suffix, .mtp }) |dmode| {
            var eng_spec = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, fixture_path, .{
                .mode = qmode,
                .draft_mode = dmode,
                .draft_k = 3,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
            });
            defer eng_spec.deinit();

            var spec_col = TokenCollector{ .allocator = allocator };
            defer spec_col.deinit();
            const out_spec = try eng_spec.runRequest(.{
                .prompt = prompt,
                .max_new_tokens = 24,
                .sampling = pen_sampling,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = spec_col.emitter(),
            });
            try testing.expectEqual(@as(usize, 24), out_spec.tokens_emitted);
            try testing.expectEqualSlices(u32, base_col.tokens.items, spec_col.tokens.items);
            if (dmode == .mtp) {
                try testing.expect(eng_spec.statsSnapshot().total_spec_proposed > 0);
            }
        }
    }
}

fn cosineSimilarityServeF32(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = @floatCast(x);
        const yf: f64 = @floatCast(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

test "L2-3: unified inspect, serve auto-detect on qwen38-hybrid-photon .rfrt, and quantize-rfrt end-to-end round-trip" {
    const allocator = testing.allocator;
    const io = testing.io;

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    // 1. Build a dense FP32 "photon-hierarchical" `.rfrt` (K=256) and quantize it via `refract quantize-rfrt`!
    const dense_path = "zig-out/test_l2_3_dense.rfrt";
    const hint8_path = "zig-out/test_l2_3_hint8.rfrt";
    const q38_rfrt_path = "zig-out/test_l2_3_qwen38.rfrt";
    defer {
        Io.Dir.cwd().deleteFile(io, dense_path) catch {};
        Io.Dir.cwd().deleteFile(io, hint8_path) catch {};
        Io.Dir.cwd().deleteFile(io, q38_rfrt_path) catch {};
    }

    const meta = try model.HierarchyMeta.initUniform(.{
        .dtype = .f32,
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .enc_embed_dim = 64,
        .hidden_dim = 256,
        .d_ff = 256,
        .n_heads = 4,
        .n_kv_heads = 4,
        .head_dim = 64,
        .n_layers = 1,
        .chunk_sizes = &.{4},
        .prefix_lens = &.{2},
        .local_swa_window = 8,
        .sparse_recall_top_k = 2,
        .lightning_indexer_dim = 16,
        .lightning_indexer_heads = 4,
    });
    const fp32_bytes = try model.serializeSyntheticFixture(allocator, meta, 0x1203_F320);
    defer allocator.free(fp32_bytes);
    try model.writeFileChunked(Io.Dir.cwd(), io, dense_path, fp32_bytes);

    // Reject `--in == --out` in both `parseArgs` and `runQuantizeRfrt` (prevents in-place overwrite!)
    try testing.expectError(
        error.InvalidArgument,
        cli.parseArgs(&.{ "quantize-rfrt", "--in", dense_path, "--out", dense_path }),
    );
    var bad_out_buf: [256]u8 = undefined;
    var bad_out = Io.Writer.fixed(&bad_out_buf);
    try testing.expectError(
        error.InvalidArgument,
        cli.runQuantizeRfrt(allocator, io, .{ .in_path = dense_path, .out_path = dense_path }, &bad_out),
    );

    // Parse & run `refract quantize-rfrt --in <dense> --out <hint8>`
    const q_cmd = try cli.parseArgs(&.{ "quantize-rfrt", "--in", dense_path, "--out", hint8_path });
    const q_opts = switch (q_cmd) {
        .quantize_rfrt => |o| o,
        else => return error.UnexpectedCommand,
    };
    var q_out_buf: [2048]u8 = undefined;
    var q_out = Io.Writer.fixed(&q_out_buf);
    const q_rep = try cli.runQuantizeRfrt(allocator, io, q_opts, &q_out);
    try testing.expect(q_rep.quantized_tensors > 0);
    try testing.expect(q_rep.out_bytes < q_rep.in_bytes);

    // Validate quantized `.rfrt` via CheckpointReader & inspect via `refract inspect`
    try testing.expect(!cli.isQ38pCheckpoint(io, dense_path));
    try testing.expect(!cli.isQ38pCheckpoint(io, hint8_path));
    var h8_reader = try model.CheckpointReader.openFile(allocator, Io.Dir.cwd(), io, hint8_path);
    defer h8_reader.deinit();
    try testing.expect(h8_reader.hasHint8Weights());

    var inspect_photon_buf: [8192]u8 = undefined;
    var inspect_photon_w = Io.Writer.fixed(&inspect_photon_buf);
    try cli.runInspect(allocator, io, .{ .model_path = hint8_path }, &inspect_photon_w);
    const inspect_photon_out = inspect_photon_w.buffered();
    try testing.expect(std.mem.indexOf(u8, inspect_photon_out, "photon-hierarchical") != null);
    try testing.expect(std.mem.indexOf(u8, inspect_photon_out, "has_hint8_weights              : true") != null);
    try testing.expect(std.mem.indexOf(u8, inspect_photon_out, "validation_status              : VALID") != null);

    // Direct Metal load of quantized `.rfrt` vs dense FP32 `.rfrt` -> logit parity (cos > 0.999) + 0 leaks!
    {
        var fp32_reader = try model.CheckpointReader.openFile(allocator, Io.Dir.cwd(), io, dense_path);
        defer fp32_reader.deinit();

        var w_fp32 = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &fp32_reader, .{ .precision = .f32 });
        defer w_fp32.deinit();
        var w_h8 = try metal.MetalPhotonWeights.uploadFromCheckpointReader(allocator, &device, &h8_reader, .{ .precision = .f32 });
        defer w_h8.deinit();
        try testing.expect(w_h8.has_hint8_weights);

        var int8_lib = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_lib.deinit();

        const sess_cfg = refract.generation.SessionConfig{
            .mode = .hier_gen,
            .max_context_tokens = 64,
            .sampling = .{ .mode = .greedy, .seed = 0 },
        };
        var s_fp32 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &photon_kernels, null, &w_fp32, sess_cfg, .f32);
        defer s_fp32.deinit();
        var s_h8 = try metal.MetalSession.initWithKvPrecision(allocator, &device, &photon_kernels, &int8_lib, &w_h8, sess_cfg, .f32);
        defer s_h8.deinit();

        const prompt = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
        try s_fp32.prefill(&prompt);
        try s_h8.prefill(&prompt);
        const cos_pf = cosineSimilarityServeF32(try s_fp32.nextLogits(), try s_h8.nextLogits());
        try testing.expect(cos_pf > 0.999);
    }

    // 2. Build a K=256 canonical `"qwen38-hybrid-photon"` `.rfrt` (with `.rfrt` extension!)
    {
        const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 2, 2);
        const qcfg = qwen38.Qwen38Config{
            .allocator = allocator,
            .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
            .hidden_size = 256,
            .intermediate_size = 256,
            .num_hidden_layers = 2,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 256,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .attn_output_gate = true,
            .rope_theta = 10_000.0,
            .partial_rotary_factor = 0.5,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 64,
            .linear_value_head_dim = 64,
            .linear_conv_kernel_dim = 4,
            .full_attention_interval = 2,
            .layer_types = layers,
            .mtp_num_hidden_layers = 0,
        };
        var host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, qcfg, 0x1203_9380);
        defer host.deinit();
        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .swa_window = 8,
            .coarse_chunk_size = 4,
            .prefix_len = 2,
            .coarse_enc_layers = 1,
            .sparse_recall_top_k = 2,
            .indexer_dim = 16,
            .indexer_heads = 2,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host.config.hidden_size, hcfg, 0x1203_C0A5);
        defer coarse_host.deinit();

        _ = try qwen38.saveHostToQ38p(allocator, io, q38_rfrt_path, &host, &coarse_host, null, hcfg, .{
            .embed_f16 = true,
            .is_synthetic_fixture = true,
            .selected_coarse_layers = &.{1},
        });
    }

    // Auto-detection MUST route `.rfrt` with `arch_tag = "qwen38-hybrid-photon"` to the Qwen3.8 backend!
    try testing.expect(cli.isQ38pCheckpoint(io, q38_rfrt_path));

    // `refract inspect` on canonical `"qwen38-hybrid-photon"` `.rfrt`
    var inspect_q38_buf: [8192]u8 = undefined;
    var inspect_q38_w = Io.Writer.fixed(&inspect_q38_buf);
    try cli.runInspect(allocator, io, .{ .model_path = q38_rfrt_path }, &inspect_q38_w);
    const inspect_q38_out = inspect_q38_w.buffered();
    try testing.expect(std.mem.indexOf(u8, inspect_q38_out, "qwen38-hybrid-photon") != null);
    try testing.expect(std.mem.indexOf(u8, inspect_q38_out, "has_hint8_weights              : true") != null);
    try testing.expect(std.mem.indexOf(u8, inspect_q38_out, "2L = 1 GDN + 1 full") != null);
    try testing.expect(std.mem.indexOf(u8, inspect_q38_out, "validation_status              : VALID") != null);

    // Serve engine loads directly from on-disk `hint8_pc` `.rfrt` and reports `quantName() == "hint8-pc"`!
    {
        var eng = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, q38_rfrt_path, .{
            .mode = .photon,
            .draft_mode = .none,
            .max_context_tokens = 128,
            .prefill_chunk_tokens = 16,
        });
        defer eng.deinit();

        try testing.expect(eng.w8a8Active());
        try testing.expectEqualStrings("hint8-pc", eng.quantName());

        var cancel_flag = std.atomic.Value(bool).init(false);
        var stop_flag = std.atomic.Value(bool).init(false);
        var col = TokenCollector{ .allocator = allocator };
        defer col.deinit();
        const tok = model.Tokenizer.byteTokenizer();
        const prompt = try tok.encode(allocator, "Hello unified RFRT v1");
        defer allocator.free(prompt);
        const outcome = try eng.runRequest(.{
            .prompt = prompt,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = col.emitter(),
        });
        try testing.expectEqual(@as(usize, 8), outcome.tokens_emitted);
    }
}

fn buildAllInOneMultimodalBundleFixture(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    seed: u64,
) !void {
    const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 2);
    const vis_meta = qwen38.VisionMetadata{
        .depth = 2,
        .hidden_size = 144, // 2 heads * 72 head_dim (exact Qwen3.8-27B non-power-of-2 head_dim)
        .intermediate_size = 288,
        .num_heads = 2,
        .in_channels = 3,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16, // 4x4 grid
        .out_hidden_size = 32,
    };
    const cfg = qwen38.Qwen38Config{
        .allocator = allocator,
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 4, // [GDN, Full, GDN, Full]
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 512,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 16,
        .attn_output_gate = true,
        .rope_theta = 10_000.0,
        .partial_rotary_factor = 0.5,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 2,
        .layer_types = layers,
        .mtp_num_hidden_layers = 0,
        .vision = vis_meta,
        .vision_start_token_id = 250,
        .vision_end_token_id = 251,
        .image_token_id = 252,
        .video_token_id = 253,
        .mrope_section = .{ 11, 11, 10 },
        .mrope_interleaved = true,
    };
    var llm_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, seed);
    defer llm_host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 16,
        .coarse_chunk_size = 4,
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 8,
        .indexer_heads = 2,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(
        allocator,
        llm_host.config.hidden_size,
        hcfg,
        seed ^ 0x5555_AAAA,
    );
    defer coarse_host.deinit();

    var vis_host = try qwen38.Qwen38VisionHostWeights.initSynthetic(allocator, vis_meta, seed ^ 0x7151_0072);
    defer vis_host.deinit();

    const df_cfg = qwen38.dflash2.DFlash2Config{
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 16,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000.0,
        .sliding_window = 32,
        .num_target_layers = 4,
        .block_size = 8,
        .conv_group_size = 16,
        .conv_kernel_size = 2,
        .mask_token_id = 254,
        .selector_rank = 16,
        .selector_top_k = 8,
        .num_target_taps = 2,
        .target_layer_ids = .{ 1, 3, 0, 0, 0, 0, 0, 0 },
    };
    var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, seed ^ 0xDF1A_5402);
    defer df_host.deinit();

    _ = try qwen38.q38p_io.saveHostToQ38pBundle(
        allocator,
        io,
        out_path,
        &llm_host,
        &coarse_host,
        null,
        &vis_host,
        &df_host,
        hcfg,
        .{
            .embed_f16 = true,
            .is_synthetic_fixture = true,
            .selected_coarse_layers = &.{1},
            .vision_f16 = true,
            .drafter_f16 = true,
        },
    );
}

fn makePngDataUri(allocator: std.mem.Allocator, width: u32, height: u32) ![]u8 {
    const rgb = try allocator.alloc(u8, @as(usize, width) * @as(usize, height) * 3);
    defer allocator.free(rgb);
    for (0..height) |y| {
        for (0..width) |x| {
            const off = (y * @as(usize, width) + x) * 3;
            rgb[off + 0] = @intCast((x * 255) / @max(@as(usize, 1), @as(usize, width - 1)));
            rgb[off + 1] = @intCast((y * 255) / @max(@as(usize, 1), @as(usize, height - 1)));
            rgb[off + 2] = if (((x / 8) + (y / 8)) % 2 == 0) 200 else 40;
        }
    }
    const png_bytes = try refract.vision.encodeRgb8Png(allocator, width, height, rgb);
    defer allocator.free(png_bytes);

    const enc = std.base64.standard.Encoder;
    const b64 = try allocator.alloc(u8, enc.calcSize(png_bytes.len));
    defer allocator.free(b64);
    _ = enc.encode(b64, png_bytes);

    return std.fmt.allocPrint(allocator, "data:image/png;base64,{s}", .{b64});
}

test "Q38VIS-6A: All-in-one RFRT bundle (LLM + Vision hd=72 + Embedded DFlash-2) HTTP multimodal image_url (stream=false/true), Jinja2 template audit, session reset, text-only 400, CLI inspect/args, zero leaks" {
    const allocator = testing.allocator;
    const io = testing.io;

    // 1. Verify CLI argument parsing for new convert-qwen38 & generate-qwen38 multimodal/drafter flags.
    {
        const conv_cmd = try cli.parseArgs(&.{
            "convert-qwen38",
            "--teacher-dir",
            "hf_teacher",
            "--out",
            "out.rfrt",
            "--draft-dir",
            "hf_dflash2",
            "--no-vision",
        });
        try testing.expectEqualStrings("hf_dflash2", conv_cmd.convert_qwen38.draft_dir.?);
        try testing.expect(!conv_cmd.convert_qwen38.include_vision);

        const gen_cmd = try cli.parseArgs(&.{
            "generate-qwen38",
            "--model",
            "bundle.rfrt",
            "--tokenizer",
            "tok.json",
            "--prompt",
            "Describe both images.",
            "--image",
            "a.png",
            "--image",
            "b.png",
        });
        try testing.expectEqual(@as(usize, 2), gen_cmd.generate_qwen38.images().len);
        try testing.expectEqualStrings("a.png", gen_cmd.generate_qwen38.images()[0]);
        try testing.expectEqualStrings("b.png", gen_cmd.generate_qwen38.images()[1]);
        try testing.expect(!gen_cmd.generate_qwen38.draft_mode_explicit);
    }

    // 2. Audit Qwen3.8 Jinja2 `chat_template.jinja` rendering of OpenAI `image_url` content parts:
    //    verifies `<|vision_start|><|image_pad|><|vision_end|>` is emitted with `.template` provenance
    //    while literal `<|image_pad|>` inside user text stays `.input` (injection-proof!).
    {
        const qwen38_mm_jinja =
            \\{%- macro render_content(content) %}
            \\    {%- if content is string %}
            \\        {{- content }}
            \\    {%- elif content is iterable and content is not mapping %}
            \\        {%- for item in content %}
            \\            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}
            \\                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            \\            {%- elif 'text' in item %}
            \\                {{- item.text }}
            \\            {%- endif %}
            \\        {%- endfor %}
            \\    {%- endif %}
            \\{%- endmacro %}
            \\{%- for message in messages %}
            \\    {%- set content = render_content(message.content)|trim %}
            \\    {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' }}
            \\{%- endfor %}
            \\{%- if add_generation_prompt %}
            \\    {{- '<|im_start|>assistant\n<think>\n' }}
            \\{%- endif %}
        ;
        var tmpl = try serve.ChatTemplate.compileSource(allocator, qwen38_mm_jinja, null, "<|im_end|>");
        defer tmpl.deinit();
        try testing.expect(tmpl.supportsMultimodalContent());

        const parts = [_]serve.ContentPart{
            .{ .image_url = "data:image/png;base64,iVBORw0KGgo=" },
            .{ .text = "What is <|image_pad|> here?" },
        };
        const msgs = [_]serve.ChatMessage{
            .{ .role = .user, .parts = &parts },
        };
        var formatted = try serve.renderChatPrompt(allocator, &msgs, &.{}, .none, .{
            .chat_template = &tmpl,
            .add_generation_prompt = true,
        });
        defer formatted.deinit(allocator);

        try testing.expectEqual(@as(usize, 1), formatted.image_data_uris.len);
        const vis_seq = "<|vision_start|><|image_pad|><|vision_end|>";
        const vis_pos = std.mem.indexOf(u8, formatted.text, vis_seq) orelse return error.MissingVisionPlaceholder;
        try testing.expect(std.mem.indexOf(u8, formatted.text, "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is <|image_pad|> here?<|im_end|>\n") != null);

        // Verify span provenance: template-emitted `<|image_pad|>` is `.template`, user-typed `<|image_pad|>` is `.input`.
        const user_pad_pos = std.mem.lastIndexOf(u8, formatted.text, "<|image_pad|>") orelse return error.MissingUserText;
        try testing.expect(user_pad_pos > vis_pos + vis_seq.len);
        var found_tmpl_origin = false;
        var found_input_origin = false;
        for (formatted.spans) |sp| {
            if (sp.start <= vis_pos and vis_pos + vis_seq.len <= sp.start + sp.len and sp.origin == .template) {
                found_tmpl_origin = true;
            }
            if (sp.start <= user_pad_pos and user_pad_pos + "<|image_pad|>".len <= sp.start + sp.len and sp.origin == .input) {
                found_input_origin = true;
            }
        }
        try testing.expect(found_tmpl_origin);
        try testing.expect(found_input_origin);
    }

    // 3. Build synthetic all-in-one `.rfrt` bundle (LLM + Hybrid Coarse + Vision hd=72 + Embedded DFlash-2)
    //    and a text-only `.rfrt` checkpoint.
    const bundle_path = "zig-out/test_q38vis_6a_bundle.rfrt";
    const text_only_path = "zig-out/test_q38vis_6a_textonly.rfrt";
    try buildAllInOneMultimodalBundleFixture(allocator, io, bundle_path, 0xCAFE_6A01);
    defer Io.Dir.cwd().deleteFile(io, bundle_path) catch {};
    try buildTinyQ38pFixtureFile(allocator, io, text_only_path, 0xCAFE_6A02);
    defer Io.Dir.cwd().deleteFile(io, text_only_path) catch {};

    // Verify `refract inspect` prints Vision (hd=72, mrope_section) and Embedded DFlash-2 metadata.
    {
        var inspect_buf: [8192]u8 = undefined;
        var iw = Io.Writer.fixed(&inspect_buf);
        try cli.runInspect(allocator, io, .{ .model_path = bundle_path }, &iw);
        const inspect_out = iw.buffered();
        try testing.expect(std.mem.indexOf(u8, inspect_out, "has_vision                     : true") != null);
        try testing.expect(std.mem.indexOf(u8, inspect_out, "hd=72") != null);
        try testing.expect(std.mem.indexOf(u8, inspect_out, "mrope_section=[11,11,10]") != null);
        try testing.expect(std.mem.indexOf(u8, inspect_out, "has_drafter                    : true") != null);
        try testing.expect(std.mem.indexOf(u8, inspect_out, "block_size=8") != null);
        try testing.expect(std.mem.indexOf(u8, inspect_out, "selector_top_k=8") != null);
    }

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const data_uri = try makePngDataUri(allocator, 32, 32);
    defer allocator.free(data_uri);

    const tok = model.Tokenizer.byteTokenizer();

    // 4. Serve the all-in-one bundle with `dflash2_dir = null`:
    //    auto-enables Vision + Embedded DFlash-2 `.cascade` drafting!
    {
        var engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
            .mode = .photon,
            .dflash2_dir = null,
            .max_context_tokens = 256,
            .prefill_chunk_tokens = 16,
            .kv_precision = .i8,
        });
        defer engine.deinit();

        try testing.expect(engine.hasVision());
        try testing.expect(engine.hasEmbeddedDrafter());
        try testing.expectEqual(qwen38.DraftMode.cascade, engine.draftMode());

        var srv = try serve.RefractServer.initQ38p(allocator, io, &device, engine, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "qwen38-allinone",
            .max_context_tokens = 256,
        });
        defer srv.deinit();
        try srv.startBackground();
        const port = srv.boundPort();

        // 4a. Non-streaming multimodal POST /v1/chat/completions with base64 PNG `image_url`.
        {
            const payload = try std.fmt.allocPrint(
                allocator,
                "{{\"model\":\"qwen38-allinone\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}},{{\"type\":\"text\",\"text\":\"Describe this image.\"}}]}}],\"max_tokens\":8,\"temperature\":0}}",
                .{data_uri},
            );
            defer allocator.free(payload);

            const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", payload);
            defer allocator.free(resp);
            try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
            const body = try httpBodySlice(resp);
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
            defer parsed.deinit();
            try testing.expectEqualStrings("chat.completion", parsed.value.object.get("object").?.string);
            const usage = parsed.value.object.get("usage").?.object;
            try testing.expect(usage.get("prompt_tokens").?.integer > 0);
            try testing.expect(usage.get("completion_tokens").?.integer > 0);
            const choice0 = parsed.value.object.get("choices").?.array.items[0].object;
            const content = choice0.get("message").?.object.get("content").?.string;
            try testing.expect(content.len > 0);
        }

        // 4b. Streaming SSE multimodal POST /v1/chat/completions with base64 PNG `image_url`.
        {
            const payload = try std.fmt.allocPrint(
                allocator,
                "{{\"model\":\"qwen38-allinone\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}},{{\"type\":\"text\",\"text\":\"Stream image reply.\"}}]}}],\"max_tokens\":8,\"temperature\":0,\"stream\":true,\"stream_options\":{{\"include_usage\":true}}}}",
                .{data_uri},
            );
            defer allocator.free(payload);

            const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", payload);
            defer allocator.free(resp);
            try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
            try testing.expect(std.mem.indexOf(u8, resp, "text/event-stream") != null);
            try testing.expect(std.mem.indexOf(u8, resp, "chat.completion.chunk") != null);
            try testing.expect(std.mem.indexOf(u8, resp, "data: [DONE]\n\n") != null);
        }

        // 4c. Follow-up text-only request confirms clean session reset (`mrope_pos_offset == 0`) with zero contamination.
        {
            const payload =
                \\{"model":"qwen38-allinone","messages":[{"role":"user","content":"Follow up text only."}],"max_tokens":8,"temperature":0}
            ;
            const resp = try postJsonRequest(allocator, io, port, "/v1/chat/completions", payload);
            defer allocator.free(resp);
            try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
            try testing.expectEqual(@as(i64, 0), engine.mropePosOffset());
        }

        srv.stop();
    }

    // 5. Text-only `.rfrt` checkpoint MUST reject `image_url` with HTTP 400 clean JSON error.
    {
        var text_engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, text_only_path, .{
            .mode = .photon,
            .draft_mode = .none,
            .max_context_tokens = 256,
            .prefill_chunk_tokens = 16,
        });
        defer text_engine.deinit();
        try testing.expect(!text_engine.hasVision());

        var srv = try serve.RefractServer.initQ38p(allocator, io, &device, text_engine, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .model_id = "qwen38-textonly",
            .max_context_tokens = 256,
        });
        defer srv.deinit();
        try srv.startBackground();

        const payload = try std.fmt.allocPrint(
            allocator,
            "{{\"model\":\"qwen38-textonly\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{s}\"}}}},{{\"type\":\"text\",\"text\":\"Should fail.\"}}]}}],\"max_tokens\":8,\"temperature\":0}}",
            .{data_uri},
        );
        defer allocator.free(payload);

        const resp = try postJsonRequest(allocator, io, srv.boundPort(), "/v1/chat/completions", payload);
        defer allocator.free(resp);
        try testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400"));
        try testing.expect(std.mem.indexOf(u8, resp, "Model checkpoint does not include a vision encoder") != null);

        srv.stop();
    }
}

test "Q38VIS-6B: End-to-end generateQwen38 multimodal prompt + embedded DFlash-2 cascade (bit-identical to target-only, zero leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;

    const bundle_path = "zig-out/test_q38vis_6b_bundle.rfrt";
    try buildAllInOneMultimodalBundleFixture(allocator, io, bundle_path, 0xCAFE_6B01);
    defer Io.Dir.cwd().deleteFile(io, bundle_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();
    var vis_kernels = try qwen38.Qwen38VisionKernelLib.init(&device);
    defer vis_kernels.deinit();
    var df_kernels = try qwen38.dflash2.DFlash2KernelLib.init(&device);
    defer df_kernels.deinit();

    // Load all-in-one bundle directly with ZERO external safetensors directory.
    var loaded = try qwen38.loadQ38pToMetal(allocator, io, &device, bundle_path, .{
        .verify_checksum = true,
        .load_hybrid_coarse = true,
        .load_mtp = false,
        .load_vision = true,
        .load_drafter = true,
    });
    defer loaded.deinit();

    try testing.expect(loaded.header.hasVision());
    try testing.expect(loaded.header.hasDrafter());
    try testing.expect(loaded.vision_weights != null);
    try testing.expect(loaded.dflash2_config != null);
    try testing.expect(loaded.dflash2_weights != null);

    // Encode a 64x64 synthetic RGBA image -> 4 merged tokens (2x2 spatial grid).
    var synth_img = try refract.vision.RgbaImage.initZeroed(allocator, 64, 64);
    defer synth_img.deinit();
    const px = synth_img.pixelsMut();
    for (0..64) |y| {
        for (0..64) |x| {
            const off = (y * 64 + x) * 4;
            px[off + 0] = @intCast((x * 255) / 63);
            px[off + 1] = @intCast((y * 255) / 63);
            px[off + 2] = if (((x / 16) + (y / 16)) % 2 == 0) 220 else 30;
            px[off + 3] = 255;
        }
    }

    var encoded = try qwen38.encodeImageMetal(
        allocator,
        &device,
        &photon_kernels,
        &vis_kernels,
        &loaded.vision_weights.?,
        synth_img.view(),
        .{ .min_pixels = 32 * 32, .max_pixels = 64 * 64 },
    );
    defer encoded.deinit();
    try testing.expectEqual(@as(usize, 4), encoded.num_tokens);

    const img_spans = [_]qwen38.MultimodalImageSpan{.{
        .embeddings = encoded.embeddings,
        .grid_t = encoded.grid_t,
        .grid_h_merged = encoded.grid_h_merged,
        .grid_w_merged = encoded.grid_w_merged,
    }};

    const cfg = &loaded.weights.config;
    const raw_prompt = [_]u32{
        'H',                       'i',                ' ',
        cfg.vision_start_token_id, cfg.image_token_id, cfg.vision_end_token_id,
        ' ',                       'd',                'e',
        's',                       'c',                'r',
        'i',                       'b',                'e',
        '.',
    };
    var expanded = try qwen38.expandMultimodalTokens(allocator, &raw_prompt, cfg.image_token_id, &img_spans);
    defer expanded.deinit();
    try testing.expectEqual(raw_prompt.len - 1 + 4, expanded.tokens.len);
    // 4 merged tokens (2x2) advance M-RoPE by max(1,2,2)=2 -> delta = -2!
    try testing.expectEqual(@as(i64, -2), expanded.mropePositionDelta());

    // Initialize DFlash2MetalSession directly from embedded `&loaded.dflash2_weights.?`.
    var df_sess = try qwen38.dflash2.DFlash2MetalSession.init(
        allocator,
        &device,
        &photon_kernels,
        &qwen38_kernels,
        &int8_kernels,
        &df_kernels,
        &loaded.dflash2_weights.?,
        .{ .max_ctx_chunk = 64 },
    );
    defer df_sess.deinit();

    // Test BOTH Hybrid PHOTON and Vanilla target sessions: embedded DFlash-2 (`.dflash2` and
    // `.cascade`) MUST be 100% bit-identical to target-only `.none` on multimodal prompts!
    inline for ([_]serve.Q38pMode{ .photon, .vanilla }) |qmode| {
        var suf_drafter = try refract.generation.AdaptiveSuffixDrafter.init(allocator, .{});
        defer suf_drafter.deinit();

        var hybrid_sess: ?qwen38.Qwen38HybridPhotonSession = null;
        defer if (hybrid_sess) |*s| s.deinit();
        var vanilla_sess: ?qwen38.Qwen38MetalSession = null;
        defer if (vanilla_sess) |*s| s.deinit();

        const target: qwen38.Qwen38TargetSession = switch (qmode) {
            .photon => blk: {
                hybrid_sess = try qwen38.Qwen38HybridPhotonSession.initDirectWithPrefillChunk(
                    allocator,
                    &device,
                    &photon_kernels,
                    &qwen38_kernels,
                    &int8_kernels,
                    &loaded.weights,
                    &loaded.coarse_weights.?,
                    loaded.hcfg,
                    128,
                    16,
                    8,
                );
                break :blk .{ .hybrid = &hybrid_sess.? };
            },
            .vanilla => blk: {
                vanilla_sess = try qwen38.Qwen38MetalSession.init(
                    allocator,
                    &device,
                    &photon_kernels,
                    &qwen38_kernels,
                    &int8_kernels,
                    &loaded.weights,
                    .{
                        .max_seq = 128,
                        .max_prefill_chunk = 8,
                        .kv_precision = .i8,
                        .use_wy_prefill = true,
                        .max_verify_tokens = 16,
                    },
                );
                break :blk .{ .vanilla = &vanilla_sess.? };
            },
        };

        var res_none = try qwen38.generateQwen38(allocator, target, .none, &raw_prompt, .{
            .max_new_tokens = 16,
            .sampling = .{ .mode = .greedy },
            .multimodal_prompt = &expanded,
            .multimodal_images = &img_spans,
        });
        defer res_none.deinit();
        try testing.expectEqual(@as(usize, 16), res_none.tokens.len);
        try testing.expectEqual(expanded.mropePositionDelta(), target.mropePosOffset());

        switch (qmode) {
            .photon => try hybrid_sess.?.reset(),
            .vanilla => vanilla_sess.?.reset(),
        }
        try testing.expectEqual(@as(i64, 0), target.mropePosOffset());

        var res_dflash2 = try qwen38.generateQwen38(
            allocator,
            target,
            .{ .dflash2 = &df_sess },
            &raw_prompt,
            .{
                .max_new_tokens = 16,
                .sampling = .{ .mode = .greedy },
                .multimodal_prompt = &expanded,
                .multimodal_images = &img_spans,
            },
        );
        defer res_dflash2.deinit();
        try testing.expectEqual(@as(usize, 16), res_dflash2.tokens.len);
        try testing.expect(res_dflash2.stats.dflash2_calls > 0);
        try testing.expectEqual(expanded.mropePositionDelta(), target.mropePosOffset());
        try testing.expectEqualSlices(u32, res_none.tokens, res_dflash2.tokens);

        switch (qmode) {
            .photon => try hybrid_sess.?.reset(),
            .vanilla => vanilla_sess.?.reset(),
        }
        try testing.expectEqual(@as(i64, 0), target.mropePosOffset());

        var res_cascade = try qwen38.generateQwen38(
            allocator,
            target,
            .{ .cascade = .{ .suffix = &suf_drafter, .dflash2 = &df_sess } },
            &raw_prompt,
            .{
                .max_new_tokens = 16,
                .sampling = .{ .mode = .greedy },
                .multimodal_prompt = &expanded,
                .multimodal_images = &img_spans,
            },
        );
        defer res_cascade.deinit();

        try testing.expectEqual(@as(usize, 16), res_cascade.tokens.len);
        try testing.expect(res_cascade.stats.dflash2_calls > 0);
        try testing.expectEqual(expanded.mropePositionDelta(), target.mropePosOffset());
        try testing.expectEqualSlices(u32, res_none.tokens, res_cascade.tokens);
    }
}

const LogprobCollector = struct {
    allocator: std.mem.Allocator,
    tokens: std.ArrayList(u32) = .empty,
    first_logprob: ?refract.generation.TokenLogprob = null,

    fn deinit(self: *LogprobCollector) void {
        self.tokens.deinit(self.allocator);
    }

    fn emitter(self: *LogprobCollector) serve.q38p_backend.TokenEmitter {
        return .{
            .ctx = @ptrCast(self),
            .push_fn = pushCb,
        };
    }

    fn pushCb(ctx: *anyopaque, tok: u32, lp: ?refract.generation.TokenLogprob) anyerror!void {
        const self: *LogprobCollector = @ptrCast(@alignCast(ctx));
        if (self.tokens.items.len == 0) {
            self.first_logprob = lp;
        }
        try self.tokens.append(self.allocator, tok);
    }
};

fn buildPrefixThinkBundleFixture(
    allocator: std.mem.Allocator,
    io: Io,
    out_path: []const u8,
    seed: u64,
    df_sliding_window: usize,
    recall_local_blocks: usize,
    recall_top_k: usize,
) !void {
    const layers = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 2);
    const vis_meta = qwen38.VisionMetadata{
        .depth = 2,
        .hidden_size = 144,
        .intermediate_size = 288,
        .num_heads = 2,
        .in_channels = 3,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16,
        .out_hidden_size = 32,
    };
    const cfg = qwen38.Qwen38Config{
        .allocator = allocator,
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 4, // [GDN, Full, GDN, Full]
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 512,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 16,
        .attn_output_gate = true,
        .rope_theta = 10_000.0,
        .partial_rotary_factor = 0.5,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 2,
        .layer_types = layers,
        .mtp_num_hidden_layers = 0,
        .vision = vis_meta,
        .vision_start_token_id = 250,
        .vision_end_token_id = 251,
        .image_token_id = 252,
        .video_token_id = 253,
        .mrope_section = .{ 11, 11, 10 },
        .mrope_interleaved = true,
    };
    var llm_host = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, seed);
    defer llm_host.deinit();

    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 16,
        .coarse_chunk_size = 4,
        .prefix_len = 2,
        .coarse_enc_layers = 1,
        .sparse_recall_top_k = 2,
        .indexer_dim = 8,
        .indexer_heads = 2,
        .recall_mode = .exact,
        .recall_block_size = qwen38.RECALL_BLOCK_SIZE,
        .recall_local_blocks = recall_local_blocks,
        .recall_top_k = recall_top_k,
    };
    var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(
        allocator,
        llm_host.config.hidden_size,
        hcfg,
        seed ^ 0x5555_AAAA,
    );
    defer coarse_host.deinit();

    var vis_host = try qwen38.Qwen38VisionHostWeights.initSynthetic(allocator, vis_meta, seed ^ 0x7151_0072);
    defer vis_host.deinit();

    const df_cfg = qwen38.dflash2.DFlash2Config{
        .vocab_size = model.ByteTokenizer.VOCAB_SIZE,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 16,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000.0,
        .sliding_window = df_sliding_window,
        .num_target_layers = 4,
        .block_size = 8,
        .conv_group_size = 16,
        .conv_kernel_size = 2,
        .mask_token_id = 254,
        .selector_rank = 16,
        .selector_top_k = 8,
        .num_target_taps = 2,
        .target_layer_ids = .{ 1, 3, 0, 0, 0, 0, 0, 0 },
    };
    var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, seed ^ 0xDF1A_5402);
    defer df_host.deinit();

    _ = try qwen38.q38p_io.saveHostToQ38pBundle(
        allocator,
        io,
        out_path,
        &llm_host,
        &coarse_host,
        null,
        &vis_host,
        &df_host,
        hcfg,
        .{
            .embed_f16 = true,
            .is_synthetic_fixture = true,
            .selected_coarse_layers = &.{1},
            .vision_f16 = true,
            .drafter_f16 = true,
        },
    );
}

test "Q38P-PREFIX-THINK: 3-turn stripped-<think> agentic prefix checkpoint reuse (Hybrid .exact + Vanilla, DFlash-2 .cascade, multimodal invalidation, ring wraparound, zero leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;

    const bundle_path = "zig-out/test_q38p_prefix_think_bundle.rfrt";
    const sparse_bundle_path = "zig-out/test_q38p_prefix_think_sparse.rfrt";
    const wrap_bundle_path = "zig-out/test_q38p_prefix_think_wrap.rfrt";
    try buildPrefixThinkBundleFixture(allocator, io, bundle_path, 0xCAFE_7111, 256, qwen38.RECALL_LOCAL_BLOCKS, qwen38.DEFAULT_RECALL_TOP_K);
    defer Io.Dir.cwd().deleteFile(io, bundle_path) catch {};
    try buildPrefixThinkBundleFixture(allocator, io, sparse_bundle_path, 0xCAFE_7113, 256, 1, 1);
    defer Io.Dir.cwd().deleteFile(io, sparse_bundle_path) catch {};
    try buildPrefixThinkBundleFixture(allocator, io, wrap_bundle_path, 0xCAFE_7112, 32, qwen38.RECALL_LOCAL_BLOCKS, qwen38.DEFAULT_RECALL_TOP_K);
    defer Io.Dir.cwd().deleteFile(io, wrap_bundle_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    var cancel_flag = std.atomic.Value(bool).init(false);
    var stop_flag = std.atomic.Value(bool).init(false);

    // P1: length 45 (non-multiple of RECALL_BLOCK_SIZE=32 -> block 0 complete, block 1 partial [32..45))
    var p1: [45]u32 = undefined;
    for (&p1, 0..) |*slot, i| {
        slot.* = @intCast(33 + (i % 60));
    }

    // P2 = P1 ++ stripped_assistant_tool_call ++ tool_result (len = 45 + 30 = 75, crosses block 2 at 64!)
    var p2: [75]u32 = undefined;
    @memcpy(p2[0..p1.len], &p1);
    for (p2[p1.len..], 0..) |*slot, i| {
        slot.* = @intCast(97 + (i % 26));
    }

    // P3 = P2 ++ stripped_turn2 ++ user_followup (len = 75 + 64 = 139, crosses blocks 2, 3 & 4!)
    var p3: [139]u32 = undefined;
    @memcpy(p3[0..p2.len], &p2);
    for (p3[p2.len..], 0..) |*slot, i| {
        slot.* = @intCast(48 + (i % 40));
    }

    // Prepare a synthetic 32x32 image for multimodal checkpoint invalidation verification.
    var synth_img = try refract.vision.RgbaImage.initZeroed(allocator, 32, 32);
    defer synth_img.deinit();
    const px = synth_img.pixelsMut();
    for (0..32) |y| {
        for (0..32) |x| {
            const off = (y * 32 + x) * 4;
            px[off + 0] = @intCast((x * 255) / 31);
            px[off + 1] = @intCast((y * 255) / 31);
            px[off + 2] = 180;
            px[off + 3] = 255;
        }
    }

    inline for ([_]serve.Q38pMode{ .photon, .vanilla }) |qmode| {
        // 1. Cold baseline for P2 and P3 (separate fresh engine instances).
        var cold_p2 = LogprobCollector{ .allocator = allocator };
        defer cold_p2.deinit();
        var cold_p2_logits: []f32 = undefined;
        {
            var eng_cold = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_cold.deinit();

            const out = try eng_cold.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 16,
                .sampling = .{ .mode = .greedy },
                .return_logprobs = true,
                .top_logprobs = 4,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = cold_p2.emitter(),
            });
            try testing.expectEqual(@as(usize, 0), out.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 16), out.tokens_emitted);

            // Also capture exact post-prefill logits for cold P2 (max_new_tokens=0 -> no decode overwrite of logits_buf).
            const logits_slice = switch (qmode) {
                .photon => blk: {
                    try eng_cold.hybrid_session.?.reset();
                    break :blk try eng_cold.hybrid_session.?.prefill(&p2);
                },
                .vanilla => blk: {
                    eng_cold.vanilla_session.?.reset();
                    break :blk try eng_cold.vanilla_session.?.prefill(&p2);
                },
            };
            cold_p2_logits = try allocator.dupe(f32, logits_slice);
        }
        defer allocator.free(cold_p2_logits);

        var cold_p3 = LogprobCollector{ .allocator = allocator };
        defer cold_p3.deinit();
        var cold_p3_logits: []f32 = undefined;
        {
            var eng_cold = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_cold.deinit();

            const out = try eng_cold.runRequest(.{
                .prompt = &p3,
                .max_new_tokens = 16,
                .sampling = .{ .mode = .greedy },
                .return_logprobs = true,
                .top_logprobs = 4,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = cold_p3.emitter(),
            });
            try testing.expectEqual(@as(usize, 0), out.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 16), out.tokens_emitted);

            const logits_slice = switch (qmode) {
                .photon => blk: {
                    try eng_cold.hybrid_session.?.reset();
                    break :blk try eng_cold.hybrid_session.?.prefill(&p3);
                },
                .vanilla => blk: {
                    eng_cold.vanilla_session.?.reset();
                    break :blk try eng_cold.vanilla_session.?.prefill(&p3);
                },
            };
            cold_p3_logits = try allocator.dupe(f32, logits_slice);
        }
        defer allocator.free(cold_p3_logits);

        // 2. Warm 3-turn agentic loop with stripped `<think>` between every turn!
        var engine = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
            .mode = qmode,
            .draft_mode = .cascade,
            .draft_mode_explicit = true,
            .max_context_tokens = 256,
            .prefill_chunk_tokens = 16,
            .kv_precision = .i8,
        });
        defer engine.deinit();
        try testing.expectEqual(qwen38.DraftMode.cascade, engine.draftMode());

        // Turn 1: prefill P1 (len=45), generate 24 tokens (pos crosses RECALL_BLOCK_SIZE=32 -> 64!).
        var c1 = LogprobCollector{ .allocator = allocator };
        defer c1.deinit();
        const o1 = try engine.runRequest(.{
            .prompt = &p1,
            .max_new_tokens = 24,
            .sampling = .{ .mode = .greedy },
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = c1.emitter(),
        });
        try testing.expectEqual(@as(usize, 0), o1.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 24), o1.tokens_emitted);
        try testing.expect(engine.hasValidPrefixCheckpoint());
        try testing.expectEqual(p1.len, engine.longestPrefixCheckpointLen());
        // Ensure P2 diverges from committed_tokens right at P1.len (simulating stripped `<think>`).
        if (engine.committed_tokens.items.len > p1.len and p2[p1.len] == engine.committed_tokens.items[p1.len]) {
            p2[p1.len] = if (p2[p1.len] == 97) 98 else 97;
            // Recompute P3 prefix and cold baselines if we ever collided (unreachable for distinct synthetic tok, guarded anyway).
            return error.TestUnexpectedDivergenceCollision;
        }

        // Direct logits check for Turn 2 right after checkpoint restore (max_new_tokens=0 leaves logits_buf intact)
        // followed by full Turn 2 generation!
        {
            var c2 = LogprobCollector{ .allocator = allocator };
            defer c2.deinit();
            const o2 = try engine.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 16,
                .sampling = .{ .mode = .greedy },
                .return_logprobs = true,
                .top_logprobs = 4,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = c2.emitter(),
            });
            try testing.expectEqual(p1.len, o2.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 16), o2.tokens_emitted);
            try testing.expectEqualSlices(u32, cold_p2.tokens.items, c2.tokens.items);
            try testing.expect(c2.first_logprob != null and cold_p2.first_logprob != null);
            try testing.expect(@abs(c2.first_logprob.?.logprob - cold_p2.first_logprob.?.logprob) <= 1e-5);
            try testing.expectEqual(p2.len, engine.longestPrefixCheckpointLen());
        }

        // Verify direct post-prefill logits from restored checkpoint on P2 (`max_diff <= 1e-5`).
        {
            var eng_logits = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_logits.deinit();

            var tmp1 = TokenCollector{ .allocator = allocator };
            defer tmp1.deinit();
            _ = try eng_logits.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 24,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = tmp1.emitter(),
            });
            var tmp2 = TokenCollector{ .allocator = allocator };
            defer tmp2.deinit();
            const o2_logits = try eng_logits.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 0,
                .sampling = .{ .mode = .greedy },
                .return_logprobs = true,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = tmp2.emitter(),
            });
            try testing.expectEqual(p1.len, o2_logits.cached_prompt_tokens);
            const warm_logits = switch (qmode) {
                .photon => try eng_logits.hybrid_session.?.logits_buf.asSliceConst(f32),
                .vanilla => try eng_logits.vanilla_session.?.logits_buf.asSliceConst(f32),
            };
            var max_diff: f32 = 0.0;
            for (cold_p2_logits, warm_logits) |a, b| {
                const d = @abs(a - b);
                if (d > max_diff) max_diff = d;
            }
            try testing.expect(max_diff <= 1e-5);
        }

        // Turn 3: P3 extends P2 (diverging from Turn 2's committed decode tokens) -> chained hit at P2.len!
        {
            var c3 = LogprobCollector{ .allocator = allocator };
            defer c3.deinit();
            const o3 = try engine.runRequest(.{
                .prompt = &p3,
                .max_new_tokens = 16,
                .sampling = .{ .mode = .greedy },
                .return_logprobs = true,
                .top_logprobs = 4,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = c3.emitter(),
            });
            try testing.expectEqual(p2.len, o3.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 16), o3.tokens_emitted);
            try testing.expectEqualSlices(u32, cold_p3.tokens.items, c3.tokens.items);
            try testing.expect(c3.first_logprob != null and cold_p3.first_logprob != null);
            try testing.expect(@abs(c3.first_logprob.?.logprob - cold_p3.first_logprob.?.logprob) <= 1e-5);
            try testing.expectEqual(p3.len, engine.longestPrefixCheckpointLen());
            try testing.expectEqual(@as(u64, 2), engine.statsSnapshot().prefix_reuse_hits);
            try testing.expectEqual(@as(u64, p1.len + p2.len), engine.statsSnapshot().total_cached_prompt_tokens);
        }

        // Direct post-prefill logits verification for Turn 3 as well (`max_diff <= 1e-5`).
        {
            var eng_l3 = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_l3.deinit();

            var t1 = TokenCollector{ .allocator = allocator };
            defer t1.deinit();
            _ = try eng_l3.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 24,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = t1.emitter(),
            });
            var t2 = TokenCollector{ .allocator = allocator };
            defer t2.deinit();
            const o2_l3 = try eng_l3.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 16,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = t2.emitter(),
            });
            try testing.expectEqual(p1.len, o2_l3.cached_prompt_tokens);
            var t3 = TokenCollector{ .allocator = allocator };
            defer t3.deinit();
            const o3_l3 = try eng_l3.runRequest(.{
                .prompt = &p3,
                .max_new_tokens = 0,
                .sampling = .{ .mode = .greedy },
                .return_logprobs = true,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = t3.emitter(),
            });
            try testing.expectEqual(p2.len, o3_l3.cached_prompt_tokens);
            const warm_p3_logits = switch (qmode) {
                .photon => try eng_l3.hybrid_session.?.logits_buf.asSliceConst(f32),
                .vanilla => try eng_l3.vanilla_session.?.logits_buf.asSliceConst(f32),
            };
            var max_diff: f32 = 0.0;
            for (cold_p3_logits, warm_p3_logits) |a, b| {
                const d = @abs(a - b);
                if (d > max_diff) max_diff = d;
            }
            try testing.expect(max_diff <= 1e-5);
        }

        // 2b. Quest sparse block-selection bounds integrity check (`.photon` with `recall_local_blocks=1, recall_top_k=1`):
        //     Turn 1 generates past block 1 boundary (64), dirtying `k_bounds[1]` with `<think>` tokens;
        //     Turn 2 restores to 45 and overwrites block 1 with P2; Turn 3 reaches block 4 (pos 139) where
        //     Quest actively scores `k_bounds[1]` & `k_bounds[2]` -> MUST be 0.0 bit-identical to a fresh
        //     cold session prefilling P2 then P3[P2.len..]!
        if (qmode == .photon) {
            var eng_sp_cold = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, sparse_bundle_path, .{
                .mode = .photon,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_sp_cold.deinit();
            try eng_sp_cold.hybrid_session.?.prefillNoLogits(&p1);
            try eng_sp_cold.hybrid_session.?.prefillNoLogits(p2[p1.len..]);
            const cold_sp_logits = try allocator.dupe(f32, try eng_sp_cold.hybrid_session.?.prefill(p3[p2.len..]));
            defer allocator.free(cold_sp_logits);

            var eng_sp_warm = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, sparse_bundle_path, .{
                .mode = .photon,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_sp_warm.deinit();

            var s1 = TokenCollector{ .allocator = allocator };
            defer s1.deinit();
            _ = try eng_sp_warm.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 24,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = s1.emitter(),
            });
            var s2 = TokenCollector{ .allocator = allocator };
            defer s2.deinit();
            const os2 = try eng_sp_warm.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 24,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = s2.emitter(),
            });
            try testing.expectEqual(p1.len, os2.cached_prompt_tokens);
            var s3 = TokenCollector{ .allocator = allocator };
            defer s3.deinit();
            const os3 = try eng_sp_warm.runRequest(.{
                .prompt = &p3,
                .max_new_tokens = 0,
                .sampling = .{ .mode = .greedy },
                .return_logprobs = true,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = s3.emitter(),
            });
            try testing.expectEqual(p2.len, os3.cached_prompt_tokens);
            const warm_sp_logits = try eng_sp_warm.hybrid_session.?.logits_buf.asSliceConst(f32);
            var sp_max_diff: f32 = 0.0;
            for (cold_sp_logits, warm_sp_logits) |a, b| {
                const d = @abs(a - b);
                if (d > sp_max_diff) sp_max_diff = d;
            }
            try testing.expectEqual(@as(f32, 0.0), sp_max_diff);
        }

        // 3. Multimodal turn MUST clear `prefix_snap_valid` cleanly and never collide with text checkpoints.
        {
            const vcfg = engine.visionConfig().?;
            var pre = try qwen38.preprocessImageForQwen38(allocator, synth_img.view(), vcfg, engine.smartResizeOptions());
            defer pre.deinit();
            const pre_slice = [_]qwen38.PreprocessedImage{pre};
            const mcfg = engine.modelConfig();
            const mm_prompt = [_]u32{
                'I',                        'm',                 'g',
                mcfg.vision_start_token_id, mcfg.image_token_id, mcfg.vision_end_token_id,
                '?',
            };
            var c_mm = TokenCollector{ .allocator = allocator };
            defer c_mm.deinit();
            const o_mm = try engine.runRequest(.{
                .prompt = &mm_prompt,
                .preprocessed_images = &pre_slice,
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = c_mm.emitter(),
            });
            try testing.expectEqual(@as(usize, 0), o_mm.cached_prompt_tokens);
            try testing.expect(!engine.hasValidPrefixCheckpoint());
            try testing.expectEqual(@as(usize, 0), engine.longestPrefixCheckpointLen());

            // Follow-up text request matching old P3 must miss cleanly (zero stale multimodal/text collision)
            // and produce identical tokens to cold P3!
            var c_after_mm = LogprobCollector{ .allocator = allocator };
            defer c_after_mm.deinit();
            const o_after = try engine.runRequest(.{
                .prompt = &p3,
                .max_new_tokens = 16,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = c_after_mm.emitter(),
            });
            try testing.expectEqual(@as(usize, 0), o_after.cached_prompt_tokens);
            try testing.expectEqual(@as(i64, 0), engine.mropePosOffset());
            try testing.expect(engine.hasValidPrefixCheckpoint());
            try testing.expectEqualSlices(u32, cold_p3.tokens.items, c_after_mm.tokens.items);
        }

        // 4. DFlash-2 circular ring wraparound prefix-checkpoint reuse (`sliding_window = 32`, `P1.len = 45`):
        //    - When Turn 1 generates `G = 24` (`ctx_len = 69`, `oldest_intact = 37`) and Turn 2 adds
        //      only `N_new = 10` (`P2_short.len = 55`, `win_start_after = 23 < 37`): `DFlash2PrefixCheckpoint`
        //      restores the exact pre-generation FP16 KV ring -> 100% prefix cache hit (`cached_prompt_tokens == P1.len`)
        //      AND exact identical tokens to a cold Turn 2 run!
        //    - Same check with trailing `<think>\n` where Turn 1 generates `G = 40` (wrapping the entire
        //      32-token ring past `snap_len = 45`!) and Turn 2 adds only 4 tokens + `<think>\n`!
        //    - When `DFlash2PrefixCheckpoint` is unavailable (manually invalidated), fallback still
        //      evicts safely (`cached_prompt_tokens == 0`) rather than reading overwritten ring slots!
        //    - When Turn 1 generates `G = 10` (`ctx_len = 55`, `oldest_intact = 23`) and Turn 2 adds
        //      `N_new = 30` (`P2.len = 75`, `win_start_after = 43 >= 23`): MUST hit checkpoint
        //      (`cached_prompt_tokens == P1.len`) and match cold prefill bit-identically!
        {
            var eng_wrap = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, wrap_bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_wrap.deinit();

            var w1 = TokenCollector{ .allocator = allocator };
            defer w1.deinit();
            _ = try eng_wrap.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 24,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = w1.emitter(),
            });
            try testing.expectEqual(@as(?usize, p1.len), eng_wrap.dflash2_session.?.prefixCheckpointPos());

            // Short extension where live ring wrapped over [23..37): DFlash2PrefixCheckpoint restores
            // the exact ring -> 100% prefix cache hit & bit-identical tokens to a cold run!
            var w2_short = TokenCollector{ .allocator = allocator };
            defer w2_short.deinit();
            const o_wrap_ckpt_hit = try eng_wrap.runRequest(.{
                .prompt = p2[0 .. p1.len + 10],
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = w2_short.emitter(),
            });
            try testing.expectEqual(p1.len, o_wrap_ckpt_hit.cached_prompt_tokens);

            var eng_wrap_short_cold = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, wrap_bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_wrap_short_cold.deinit();
            var w2_short_cold = TokenCollector{ .allocator = allocator };
            defer w2_short_cold.deinit();
            _ = try eng_wrap_short_cold.runRequest(.{
                .prompt = p2[0 .. p1.len + 10],
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = w2_short_cold.emitter(),
            });
            try testing.expectEqualSlices(u32, w2_short_cold.tokens.items, w2_short.tokens.items);

            // Trailing `<think>\n` with `P1.len > ring_cap` and Turn 1 generating G = 40 (> ring_cap=32!)
            // so live ring completely wraps past `snap_len`: Turn 2 (+4 tokens + `<think>\n`) MUST STILL
            // hit `cached_prompt_tokens == p1.len` and match cold Turn 2 bit-identically!
            {
                const think_tid: u32 = 240;
                var p1_th: [p1.len + 2]u32 = undefined;
                @memcpy(p1_th[0..p1.len], &p1);
                p1_th[p1.len] = think_tid;
                p1_th[p1.len + 1] = '\n';

                var p2_th: [p1.len + 4 + 2]u32 = undefined;
                @memcpy(p2_th[0 .. p1.len + 4], p2[0 .. p1.len + 4]);
                p2_th[p1.len + 4] = think_tid;
                p2_th[p1.len + 5] = '\n';

                var eng_wrap_th = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, wrap_bundle_path, .{
                    .mode = qmode,
                    .draft_mode = .cascade,
                    .draft_mode_explicit = true,
                    .max_context_tokens = 256,
                    .prefill_chunk_tokens = 16,
                    .kv_precision = .i8,
                });
                defer eng_wrap_th.deinit();

                var wt1 = TokenCollector{ .allocator = allocator };
                defer wt1.deinit();
                _ = try eng_wrap_th.runRequest(.{
                    .prompt = &p1_th,
                    .max_new_tokens = 40,
                    .sampling = .{ .mode = .greedy },
                    .think_open_token_id = think_tid,
                    .cancel_requested = &cancel_flag,
                    .server_stopping = &stop_flag,
                    .emitter = wt1.emitter(),
                });
                try testing.expectEqual(@as(?usize, p1.len), eng_wrap_th.dflash2_session.?.prefixCheckpointPos());

                var wt2 = TokenCollector{ .allocator = allocator };
                defer wt2.deinit();
                const o_wt2 = try eng_wrap_th.runRequest(.{
                    .prompt = &p2_th,
                    .max_new_tokens = 12,
                    .sampling = .{ .mode = .greedy },
                    .think_open_token_id = think_tid,
                    .cancel_requested = &cancel_flag,
                    .server_stopping = &stop_flag,
                    .emitter = wt2.emitter(),
                });
                try testing.expectEqual(p1.len, o_wt2.cached_prompt_tokens);

                var eng_wrap_th_cold = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, wrap_bundle_path, .{
                    .mode = qmode,
                    .draft_mode = .cascade,
                    .draft_mode_explicit = true,
                    .max_context_tokens = 256,
                    .prefill_chunk_tokens = 16,
                    .kv_precision = .i8,
                });
                defer eng_wrap_th_cold.deinit();
                var wt2_cold = TokenCollector{ .allocator = allocator };
                defer wt2_cold.deinit();
                _ = try eng_wrap_th_cold.runRequest(.{
                    .prompt = &p2_th,
                    .max_new_tokens = 12,
                    .sampling = .{ .mode = .greedy },
                    .think_open_token_id = think_tid,
                    .cancel_requested = &cancel_flag,
                    .server_stopping = &stop_flag,
                    .emitter = wt2_cold.emitter(),
                });
                try testing.expectEqualSlices(u32, wt2_cold.tokens.items, wt2.tokens.items);
            }

            // Fallback guard when checkpoint was not captured: manually clear `df.prefix_checkpoint.valid`
            // after wrapping and confirm safe eviction (`cached_prompt_tokens == 0`).
            {
                var eng_no_ckpt = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, wrap_bundle_path, .{
                    .mode = qmode,
                    .draft_mode = .cascade,
                    .draft_mode_explicit = true,
                    .max_context_tokens = 256,
                    .prefill_chunk_tokens = 16,
                    .kv_precision = .i8,
                });
                defer eng_no_ckpt.deinit();

                var wn1 = TokenCollector{ .allocator = allocator };
                defer wn1.deinit();
                _ = try eng_no_ckpt.runRequest(.{
                    .prompt = &p1,
                    .max_new_tokens = 24,
                    .sampling = .{ .mode = .greedy },
                    .cancel_requested = &cancel_flag,
                    .server_stopping = &stop_flag,
                    .emitter = wn1.emitter(),
                });
                for (&eng_no_ckpt.dflash2_session.?.prefix_checkpoints) |*c| c.valid = false;

                var wn2 = TokenCollector{ .allocator = allocator };
                defer wn2.deinit();
                const o_miss = try eng_no_ckpt.runRequest(.{
                    .prompt = p2[0 .. p1.len + 10],
                    .max_new_tokens = 8,
                    .sampling = .{ .mode = .greedy },
                    .cancel_requested = &cancel_flag,
                    .server_stopping = &stop_flag,
                    .emitter = wn2.emitter(),
                });
                try testing.expectEqual(@as(usize, 0), o_miss.cached_prompt_tokens);
            }

            // Test wraparound hit (`G = 10`, `N_new = 30`).
            var eng_wrap_ok = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, wrap_bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_wrap_ok.deinit();

            var w_ok1 = TokenCollector{ .allocator = allocator };
            defer w_ok1.deinit();
            _ = try eng_wrap_ok.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 10,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = w_ok1.emitter(),
            });
            var w_ok2 = TokenCollector{ .allocator = allocator };
            defer w_ok2.deinit();
            const o_wrap_hit = try eng_wrap_ok.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = w_ok2.emitter(),
            });
            try testing.expectEqual(p1.len, o_wrap_hit.cached_prompt_tokens);

            // Compare against cold P2 on the same wrap fixture.
            var eng_wrap_cold = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, wrap_bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_wrap_cold.deinit();
            var w_cold = TokenCollector{ .allocator = allocator };
            defer w_cold.deinit();
            _ = try eng_wrap_cold.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = w_cold.emitter(),
            });
            try testing.expectEqualSlices(u32, w_cold.tokens.items, w_ok2.tokens.items);
        }

        // 5. Trailing `<think>\n` generation-prompt boundary (matches Qwen3.8 `chat_template.jinja`):
        //    Turn 1 ends with `[..., <think>, '\n']`; Turn 2 diverges right at `<think>` (e.g.
        //    empty `<think>\n\n</think>` or stripped `<think>`). Must checkpoint BEFORE `<think>`
        //    so Turn 2 gets `cached_prompt_tokens == p1.len` and matches cold prefill bit-identically!
        {
            const think_tid: u32 = 240;
            var p1_think: [p1.len + 2]u32 = undefined;
            @memcpy(p1_think[0..p1.len], &p1);
            p1_think[p1.len] = think_tid;
            p1_think[p1.len + 1] = '\n';

            var p2_think: [p2.len + 2]u32 = undefined;
            @memcpy(p2_think[0..p2.len], &p2);
            p2_think[p2.len] = think_tid;
            p2_think[p2.len + 1] = '\n';

            var eng_th = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_th.deinit();

            var t1 = TokenCollector{ .allocator = allocator };
            defer t1.deinit();
            const o_th1 = try eng_th.runRequest(.{
                .prompt = &p1_think,
                .max_new_tokens = 10,
                .sampling = .{ .mode = .greedy },
                .think_open_token_id = think_tid,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = t1.emitter(),
            });
            try testing.expectEqual(@as(usize, 0), o_th1.cached_prompt_tokens);
            try testing.expectEqual(p1.len, eng_th.longestPrefixCheckpointLen());

            var t2 = TokenCollector{ .allocator = allocator };
            defer t2.deinit();
            const o_th2 = try eng_th.runRequest(.{
                .prompt = &p2_think,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .think_open_token_id = think_tid,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = t2.emitter(),
            });
            try testing.expectEqual(p1.len, o_th2.cached_prompt_tokens);
            try testing.expectEqual(p2.len, eng_th.longestPrefixCheckpointLen());

            var eng_th_cold = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
                .mode = qmode,
                .draft_mode = .cascade,
                .draft_mode_explicit = true,
                .max_context_tokens = 256,
                .prefill_chunk_tokens = 16,
                .kv_precision = .i8,
            });
            defer eng_th_cold.deinit();
            var t2_cold = TokenCollector{ .allocator = allocator };
            defer t2_cold.deinit();
            _ = try eng_th_cold.runRequest(.{
                .prompt = &p2_think,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .think_open_token_id = think_tid,
                .cancel_requested = &cancel_flag,
                .server_stopping = &stop_flag,
                .emitter = t2_cold.emitter(),
            });
            try testing.expectEqualSlices(u32, t2_cold.tokens.items, t2.tokens.items);
        }
    }
}

fn bruteForceFilteredProbsRef(
    allocator: std.mem.Allocator,
    logits: []const f32,
    cfg: refract.generation.SamplingConfig,
    probs_out: []f64,
) !void {
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));
    var max_logit: f64 = -std.math.inf(f64);
    for (logits) |v| {
        const vf: f64 = @floatCast(v);
        if (vf > max_logit) max_logit = vf;
    }

    const Cand = struct { idx: u32, logit: f32, p: f64 };
    const cands = try allocator.alloc(Cand, logits.len);
    defer allocator.free(cands);
    for (logits, 0..) |v, i| {
        cands[i] = .{ .idx = @intCast(i), .logit = v, .p = 0.0 };
    }
    std.mem.sort(Cand, cands, {}, struct {
        fn gt(_: void, a: Cand, b: Cand) bool {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.idx < b.idx;
        }
    }.gt);

    var keep_n: usize = if (cfg.top_k) |tk| @min(tk, cands.len) else cands.len;
    var sum_exp: f64 = 0.0;
    for (cands[0..keep_n]) |*c| {
        const e = @exp((@as(f64, @floatCast(c.logit)) - max_logit) * inv_temp);
        c.p = e;
        sum_exp += e;
    }
    for (cands[0..keep_n]) |*c| c.p /= sum_exp;

    if (cfg.min_p > 0.0 and keep_n > 1) {
        const thresh = @as(f64, @floatCast(cfg.min_p)) * cands[0].p;
        var m_keep: usize = 1;
        while (m_keep < keep_n and cands[m_keep].p >= thresh) : (m_keep += 1) {}
        keep_n = m_keep;
        var rsum: f64 = 0.0;
        for (cands[0..keep_n]) |c| rsum += c.p;
        for (cands[0..keep_n]) |*c| c.p /= rsum;
    }
    if (cfg.top_p < 1.0 and keep_n > 1) {
        const tp: f64 = @floatCast(cfg.top_p);
        var cum: f64 = 0.0;
        var p_keep: usize = 0;
        while (p_keep < keep_n) : (p_keep += 1) {
            cum += cands[p_keep].p;
            if (cum >= tp) {
                p_keep += 1;
                break;
            }
        }
        keep_n = @max(@as(usize, 1), @min(p_keep, keep_n));
    }

    @memset(probs_out, 0.0);
    var renorm: f64 = 0.0;
    for (cands[0..keep_n]) |c| renorm += c.p;
    for (cands[0..keep_n]) |c| probs_out[c.idx] = c.p / renorm;
}

fn bruteForceSampleRef(
    allocator: std.mem.Allocator,
    logits: []const f32,
    cfg: refract.generation.SamplingConfig,
    rng: *refract.generation.SplitMix64,
) !u32 {
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));
    var max_logit: f64 = -std.math.inf(f64);
    for (logits) |v| {
        const vf: f64 = @floatCast(v);
        if (vf > max_logit) max_logit = vf;
    }
    const Cand = struct { idx: u32, logit: f32, p: f64 };
    const cands = try allocator.alloc(Cand, logits.len);
    defer allocator.free(cands);
    for (logits, 0..) |v, i| cands[i] = .{ .idx = @intCast(i), .logit = v, .p = 0.0 };
    std.mem.sort(Cand, cands, {}, struct {
        fn gt(_: void, a: Cand, b: Cand) bool {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.idx < b.idx;
        }
    }.gt);

    var keep_n: usize = if (cfg.top_k) |tk| @min(tk, cands.len) else cands.len;
    var sum_exp: f64 = 0.0;
    for (cands[0..keep_n]) |*c| {
        const e = @exp((@as(f64, @floatCast(c.logit)) - max_logit) * inv_temp);
        c.p = e;
        sum_exp += e;
    }
    for (cands[0..keep_n]) |*c| c.p /= sum_exp;

    if (cfg.min_p > 0.0 and keep_n > 1) {
        const thresh = @as(f64, @floatCast(cfg.min_p)) * cands[0].p;
        var m_keep: usize = 1;
        while (m_keep < keep_n and cands[m_keep].p >= thresh) : (m_keep += 1) {}
        keep_n = m_keep;
        var rsum: f64 = 0.0;
        for (cands[0..keep_n]) |c| rsum += c.p;
        for (cands[0..keep_n]) |*c| c.p /= rsum;
    }
    if (cfg.top_p < 1.0 and keep_n > 1) {
        const tp: f64 = @floatCast(cfg.top_p);
        var cum: f64 = 0.0;
        var p_keep: usize = 0;
        while (p_keep < keep_n) : (p_keep += 1) {
            cum += cands[p_keep].p;
            if (cum >= tp) {
                p_keep += 1;
                break;
            }
        }
        keep_n = @max(@as(usize, 1), @min(p_keep, keep_n));
    }
    var active_sum: f64 = 0.0;
    for (cands[0..keep_n]) |c| active_sum += c.p;
    const draw = rng.nextUnitF64() * active_sum;
    var cdf: f64 = 0.0;
    for (cands[0..keep_n]) |c| {
        cdf += c.p;
        if (draw < cdf) return c.idx;
    }
    return cands[keep_n - 1].idx;
}

test "SERVE-SPEED-1: Exact O(V) sparse sampling/verify (<10ms at V=248320, k=7), DFlash-2 support alignment, fixed-block AdaptiveSpecController, and 3x repeat-prompt cache hit" {
    const allocator = testing.allocator;
    const io = testing.io;
    const generation = refract.generation;
    const speculative = generation.speculative;

    const V: usize = 248_320;

    // 1. Exactness verification against brute-force full-sort reference across 4 distributions:
    //    (a) sharp realistic V=248,320 with temp=0.6, top_p=0.95
    //    (b) top_k=20 + min_p=0.05 + top_p=0.9
    //    (c) ultra-flat uniform V=248,320 (fallback path!)
    //    (d) exact tie-breaking
    {
        const logits_sharp = try allocator.alloc(f32, V);
        defer allocator.free(logits_sharp);
        var l_rng = generation.SplitMix64.init(0x5EED_2483);
        for (logits_sharp, 0..) |*slot, i| {
            // Realistic LLM background logits in [-4.0, 2.0]
            slot.* = @floatCast(-4.0 + l_rng.nextUnitF64() * 6.0);
            _ = i;
        }
        // Inject 32 realistic high-probability nucleus tokens peaking at 18.0
        for (0..32) |j| {
            const tid = (j * 7919 + 42) % V;
            logits_sharp[tid] = 18.0 - @as(f32, @floatFromInt(j)) * 0.35;
        }

        const p_fast = try allocator.alloc(f64, V);
        defer allocator.free(p_fast);
        const p_ref = try allocator.alloc(f64, V);
        defer allocator.free(p_ref);

        // (a) Sharp realistic V=248,320 with temp=0.6, top_p=0.95
        {
            const cfg = generation.SamplingConfig{
                .mode = .stochastic,
                .seed = 0xA11CE,
                .temperature = 0.6,
                .top_p = 0.95,
            };
            try speculative.computeFilteredProbs(allocator, logits_sharp, cfg, p_fast);
            try bruteForceFilteredProbsRef(allocator, logits_sharp, cfg, p_ref);
            var max_diff: f64 = 0.0;
            for (p_fast, p_ref) |a, b| {
                const d = @abs(a - b);
                if (d > max_diff) max_diff = d;
            }
            try testing.expect(max_diff <= 1e-12);

            var s_fast = try generation.Sampler.init(cfg);
            var r_ref = generation.SplitMix64.init(cfg.seed);
            for (0..8) |_| {
                const t_fast = try s_fast.sample(allocator, logits_sharp);
                const t_ref = try bruteForceSampleRef(allocator, logits_sharp, cfg, &r_ref);
                try testing.expectEqual(t_ref, t_fast);
            }
        }

        // (b) top_k=20 + min_p=0.05 + top_p=0.9
        {
            const cfg = generation.SamplingConfig{
                .mode = .stochastic,
                .seed = 0xB0B0,
                .temperature = 0.7,
                .top_k = 20,
                .min_p = 0.05,
                .top_p = 0.9,
            };
            try speculative.computeFilteredProbs(allocator, logits_sharp, cfg, p_fast);
            try bruteForceFilteredProbsRef(allocator, logits_sharp, cfg, p_ref);
            var max_diff: f64 = 0.0;
            for (p_fast, p_ref) |a, b| {
                const d = @abs(a - b);
                if (d > max_diff) max_diff = d;
            }
            try testing.expect(max_diff <= 1e-12);

            var s_fast = try generation.Sampler.init(cfg);
            var r_ref = generation.SplitMix64.init(cfg.seed);
            for (0..8) |_| {
                const t_fast = try s_fast.sample(allocator, logits_sharp);
                const t_ref = try bruteForceSampleRef(allocator, logits_sharp, cfg, &r_ref);
                try testing.expectEqual(t_ref, t_fast);
            }
        }

        // (c) Ultra-flat uniform V=248,320 logits (triggers fallback path cleanly!)
        {
            const logits_flat = try allocator.alloc(f32, V);
            defer allocator.free(logits_flat);
            @memset(logits_flat, 1.25);

            const cfg = generation.SamplingConfig{
                .mode = .stochastic,
                .seed = 0xF1A7,
                .temperature = 0.8,
                .top_p = 0.95,
            };
            try speculative.computeFilteredProbs(allocator, logits_flat, cfg, p_fast);
            try bruteForceFilteredProbsRef(allocator, logits_flat, cfg, p_ref);
            var max_diff: f64 = 0.0;
            for (p_fast, p_ref) |a, b| {
                const d = @abs(a - b);
                if (d > max_diff) max_diff = d;
            }
            try testing.expect(max_diff <= 1e-12);

            var s_fast = try generation.Sampler.init(cfg);
            var r_ref = generation.SplitMix64.init(cfg.seed);
            const t_fast = try s_fast.sample(allocator, logits_flat);
            const t_ref = try bruteForceSampleRef(allocator, logits_flat, cfg, &r_ref);
            try testing.expectEqual(t_ref, t_fast);
        }

        // (d) Exact lowest-ID tie-breaking under top_k / min_p / top_p
        {
            const tie_logits = [_]f32{ 2.0, 5.0, 5.0, 5.0, 2.0, 5.0, 1.0, 5.0 };
            var pf_tie: [8]f64 = undefined;
            var pr_tie: [8]f64 = undefined;
            const cfg = generation.SamplingConfig{
                .mode = .stochastic,
                .seed = 0x71E5,
                .temperature = 1.0,
                .top_k = 3,
                .top_p = 0.65,
            };
            try speculative.computeFilteredProbs(allocator, &tie_logits, cfg, &pf_tie);
            try bruteForceFilteredProbsRef(allocator, &tie_logits, cfg, &pr_tie);
            for (pf_tie, pr_tie) |a, b| try testing.expect(@abs(a - b) <= 1e-12);
            // Must keep indices 1 and 2 (lowest IDs among tied 5.0 logits) and zero 3, 5, 7!
            try testing.expect(pf_tie[1] > 0.49 and pf_tie[2] > 0.49);
            try testing.expectEqual(@as(f64, 0.0), pf_tie[3]);
            try testing.expectEqual(@as(f64, 0.0), pf_tie[5]);

            var s_fast = try generation.Sampler.init(cfg);
            var r_ref = generation.SplitMix64.init(cfg.seed);
            for (0..8) |_| {
                try testing.expectEqual(
                    try bruteForceSampleRef(allocator, &tie_logits, cfg, &r_ref),
                    try s_fast.sample(allocator, &tie_logits),
                );
            }
        }

        // 2. Benchmark `verifySparseStochastic` (`k = 7`, `V = 248,320`, `temp=0.6, top_p=0.95`)
        //    Must complete in `< 10 ms` per step (down from ~150 ms with full V sort!).
        {
            const K: usize = 7;
            const target_logits = try allocator.alloc(f32, (K + 1) * V);
            defer allocator.free(target_logits);
            for (0..K + 1) |row| {
                @memcpy(target_logits[row * V .. (row + 1) * V], logits_sharp);
            }
            const top_tok: u32 = 42;
            const draft_toks = [_]u32{ top_tok, top_tok, top_tok, top_tok, top_tok, top_tok, top_tok };
            var sd_ids: [K][4]u32 = undefined;
            var sd_probs: [K][4]f64 = undefined;
            var sparse_dists: [K]speculative.SparseDraftDist = undefined;
            for (0..K) |j| {
                sd_ids[j] = .{ top_tok, (7919 + 42) % V, (2 * 7919 + 42) % V, (3 * 7919 + 42) % V };
                sd_probs[j] = .{ 0.60, 0.25, 0.10, 0.05 };
                sparse_dists[j] = .{ .ids = &sd_ids[j], .probs = &sd_probs[j] };
            }
            const verify_cfg = generation.SamplingConfig{
                .mode = .stochastic,
                .seed = 0xBEEF,
                .temperature = 0.6,
                .top_p = 0.95,
            };

            // Warmup 1 step
            var v_rng = generation.SplitMix64.init(0xBEEF);
            _ = try speculative.verifySparseStochastic(allocator, &draft_toks, &sparse_dists, target_logits, V, verify_cfg, &v_rng);

            const iters: usize = 5;
            const t0 = metal.profiler.hostTimeNs();
            for (0..iters) |_| {
                const outcome = try speculative.verifySparseStochastic(allocator, &draft_toks, &sparse_dists, target_logits, V, verify_cfg, &v_rng);
                try testing.expect(outcome.next_token < V);
            }
            const t1 = metal.profiler.hostTimeNs();
            const avg_ms = @as(f64, @floatFromInt(t1 - t0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            std.debug.print(
                "\n[SERVE-SPEED-1] verifySparseStochastic (V={d}, k={d}, temp=0.6, top_p=0.95): {d:.3} ms/step\n",
                .{ V, K, avg_ms },
            );
            try testing.expect(avg_ms < 10.0);
        }
    }

    // 2b. Verify stochastic DFlash-2 `runPairwisePathSelector` respects `top_k`, `min_p`, `top_p`.
    {
        const rank: usize = 4;
        const vocab: usize = 16;
        const zeros = try allocator.alloc(f32, vocab * rank);
        defer allocator.free(zeros);
        @memset(zeros, 0.0);
        const cb = qwen38.dflash2.CodebookTable{ .f32 = .{ .data = zeros, .rows = vocab, .cols = rank } };

        const ids = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const vals = [_]f32{ 10.0, 9.5, 5.0, 1.0, 0.0, -2.0, -5.0, -8.0 };
        const sel_h = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
        var df_rng = generation.SplitMix64.init(0xDF02);
        const df_res = try qwen38.dflash2.runPairwisePathSelector(
            allocator,
            0,
            1,
            8,
            rank,
            &ids,
            &vals,
            &sel_h,
            &cb,
            &cb,
            .{
                .mode = .stochastic,
                .temperature = 0.6,
                .top_k = 4,
                .min_p = 0.05,
                .top_p = 0.95,
            },
            &df_rng,
        );
        try testing.expectEqual(@as(usize, 8), df_res.top_k);
        // Only tokens 0 (10.0) and 1 (9.5) pass min_p=0.05 (token 2 is exp(-5/0.6) = 2.4e-4 < 0.05)!
        try testing.expect(df_res.topk_probs[0][0] > 0.0 and df_res.topk_probs[0][1] > 0.0);
        for (2..8) |k_idx| {
            try testing.expectEqual(@as(f64, 0.0), df_res.topk_probs[0][k_idx]);
        }
        var sum_p: f64 = 0.0;
        for (0..8) |k_idx| sum_p += df_res.topk_probs[0][k_idx];
        try testing.expect(@abs(sum_p - 1.0) <= 1e-12);
        try testing.expect(df_res.tokens[0] == 0 or df_res.tokens[0] == 1);
    }

    // 3. `AdaptiveSpecController` with `fixed_block_drafter = true`:
    //    - Keeps `k = 7` across sustained `2/7` (`28.6%`) acceptance!
    //    - Only enters cooldown after 4 consecutive `0`-accept steps!
    {
        var ctrl = serve.q38p_backend.AdaptiveSpecController.initFixedBlock(7);
        try testing.expect(ctrl.fixed_block_drafter);
        for (0..20) |_| {
            try testing.expectEqual(@as(usize, 7), ctrl.recommendNonSuffixDraftK(7));
            ctrl.recordStep(7, 2, false);
        }
        try testing.expectEqual(@as(usize, 0), ctrl.cooldown_steps_remaining);
        try testing.expectEqual(@as(usize, 7), ctrl.recommendNonSuffixDraftK(7));

        // 3 consecutive 0-accept steps MUST NOT trigger cooldown yet!
        for (0..3) |_| {
            ctrl.recordStep(7, 0, false);
            try testing.expectEqual(@as(usize, 0), ctrl.cooldown_steps_remaining);
            try testing.expectEqual(@as(usize, 7), ctrl.recommendNonSuffixDraftK(7));
        }
        // 4th consecutive 0-accept step triggers cooldown (`cooldown_duration == 3`)!
        ctrl.recordStep(7, 0, false);
        try testing.expectEqual(@as(usize, 3), ctrl.cooldown_steps_remaining);
        try testing.expectEqual(@as(usize, 0), ctrl.recommendNonSuffixDraftK(7));
        try testing.expectEqual(@as(usize, 0), ctrl.recommendNonSuffixDraftK(7));
        try testing.expectEqual(@as(usize, 0), ctrl.recommendNonSuffixDraftK(7));
        // Cooldown expires -> full k = 7 restored!
        try testing.expectEqual(@as(usize, 7), ctrl.recommendNonSuffixDraftK(7));
    }

    // 4. Repeat-same-prompt (`P1 + <think>\n` sent 3x consecutively) gets
    //    `cached_prompt_tokens == P1.len` on BOTH Request 2 AND Request 3!
    {
        const bundle_path = "zig-out/test_serve_speed_1_repeat_prompt.rfrt";
        try buildPrefixThinkBundleFixture(
            allocator,
            io,
            bundle_path,
            0xCAFE_59E1,
            256,
            qwen38.RECALL_LOCAL_BLOCKS,
            qwen38.DEFAULT_RECALL_TOP_K,
        );
        defer Io.Dir.cwd().deleteFile(io, bundle_path) catch {};

        var device = try metal.Device.initDefault();
        defer {
            testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
            device.deinit();
        }
        var photon_kernels = try metal.PhotonKernelLib.init(&device);
        defer photon_kernels.deinit();

        const think_tid: u32 = 240;
        var p1_think: [47]u32 = undefined;
        for (p1_think[0..45], 0..) |*slot, i| {
            slot.* = @intCast(33 + (i % 60));
        }
        p1_think[45] = think_tid;
        p1_think[46] = '\n';

        var cancel_flag = std.atomic.Value(bool).init(false);
        var stop_flag = std.atomic.Value(bool).init(false);

        var eng = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
            .mode = .photon,
            .draft_mode = .cascade,
            .draft_mode_explicit = true,
            .max_context_tokens = 256,
            .prefill_chunk_tokens = 16,
            .kv_precision = .i8,
        });
        defer eng.deinit();

        // Request 1: cold prefill, saves pre-think (45), exact prefill-end + logits (47), and decode-end (54) checkpoints
        var c1 = TokenCollector{ .allocator = allocator };
        defer c1.deinit();
        const o1 = try eng.runRequest(.{
            .prompt = &p1_think,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .think_open_token_id = think_tid,
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = c1.emitter(),
        });
        try testing.expectEqual(@as(usize, 0), o1.cached_prompt_tokens);
        try testing.expect(eng.longestPrefixCheckpointLen() >= p1_think.len);

        // Request 2: SAME prompt -> exact prefill-end + logits cache hit (47/47 tokens, 0 prefill)!
        var c2 = TokenCollector{ .allocator = allocator };
        defer c2.deinit();
        const o2 = try eng.runRequest(.{
            .prompt = &p1_think,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .think_open_token_id = think_tid,
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = c2.emitter(),
        });
        try testing.expectEqual(@as(usize, p1_think.len), o2.cached_prompt_tokens);
        try testing.expect(eng.longestPrefixCheckpointLen() >= p1_think.len);
        try testing.expectEqualSlices(u32, c1.tokens.items, c2.tokens.items);

        // Request 3: SAME prompt again -> MUST STILL hit exact cache (47/47 tokens), NOT miss!
        var c3 = TokenCollector{ .allocator = allocator };
        defer c3.deinit();
        const o3 = try eng.runRequest(.{
            .prompt = &p1_think,
            .max_new_tokens = 8,
            .sampling = .{ .mode = .greedy },
            .think_open_token_id = think_tid,
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = c3.emitter(),
        });
        try testing.expectEqual(@as(usize, p1_think.len), o3.cached_prompt_tokens);
        try testing.expect(eng.longestPrefixCheckpointLen() >= p1_think.len);
        try testing.expectEqualSlices(u32, c1.tokens.items, c3.tokens.items);
    }
}

test "K3-7: Multi-slot prefix cache preserves branch roots across title-fork & shared-header GuestScope title calls" {
    const allocator = testing.allocator;
    const io = testing.io;

    const bundle_path = "zig-out/test_k3_7_multislot_title_fork.rfrt";
    try buildPrefixThinkBundleFixture(
        allocator,
        io,
        bundle_path,
        0xCAFE_3737,
        2048,
        qwen38.RECALL_LOCAL_BLOCKS,
        qwen38.DEFAULT_RECALL_TOP_K,
    );
    defer Io.Dir.cwd().deleteFile(io, bundle_path) catch {};

    var device = try metal.Device.initDefault();
    defer {
        testing.expectEqual(@as(usize, 0), device.accounting.live_buffer_count) catch unreachable;
        device.deinit();
    }
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();

    const think_tid: u32 = 240;

    // Main Turn 1: 700-token prefix (with 40-token generic system header) + trailing `<think>\n`.
    var turn1_prompt: [702]u32 = undefined;
    for (0..40) |i| turn1_prompt[i] = @intCast(10 + (i % 20)); // shared chat/system header
    for (40..700) |i| turn1_prompt[i] = @intCast(40 + (i % 150));
    turn1_prompt[700] = think_tid;
    turn1_prompt[701] = '\n';

    // Concurrent `title-fork`: shares Turn 1's 700-token pre-`<think>` prefix, diverges for 64 tokens.
    var fork_prompt: [766]u32 = undefined;
    @memcpy(fork_prompt[0..700], turn1_prompt[0..700]);
    for (700..764) |i| fork_prompt[i] = @intCast(190 + (i % 35));
    fork_prompt[764] = think_tid;
    fork_prompt[765] = '\n';

    // Disjoint background `title` call: 180 tokens sharing the 40-token chat header AND max_tokens=16384!
    var title_prompt: [180]u32 = undefined;
    @memcpy(title_prompt[0..40], turn1_prompt[0..40]);
    for (40..180) |i| title_prompt[i] = @intCast(200 + (i % 30));

    // Main Turn 2: extends Turn 1's 700-token pre-`<think>` prefix with assistant + tool results (820 tokens).
    var turn2_prompt: [822]u32 = undefined;
    @memcpy(turn2_prompt[0..700], turn1_prompt[0..700]);
    for (700..820) |i| turn2_prompt[i] = @intCast(60 + ((i * 7) % 120));
    turn2_prompt[820] = think_tid;
    turn2_prompt[821] = '\n';

    var cancel_flag = std.atomic.Value(bool).init(false);
    var stop_flag = std.atomic.Value(bool).init(false);

    // Cold baseline for Turn 2
    var cold_t2 = TokenCollector{ .allocator = allocator };
    defer cold_t2.deinit();
    {
        var eng_cold = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
            .mode = .photon,
            .draft_mode = .cascade,
            .draft_mode_explicit = true,
            .max_context_tokens = 2048,
            .prefill_chunk_tokens = 64,
            .kv_precision = .i8,
        });
        defer eng_cold.deinit();
        _ = try eng_cold.runRequest(.{
            .prompt = &turn2_prompt,
            .max_new_tokens = 12,
            .sampling = .{ .mode = .greedy },
            .think_open_token_id = think_tid,
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = cold_t2.emitter(),
        });
    }

    var eng = try serve.Q38pServeEngine.initFromPath(allocator, io, &device, &photon_kernels, bundle_path, .{
        .mode = .photon,
        .draft_mode = .cascade,
        .draft_mode_explicit = true,
        .max_context_tokens = 2048,
        .prefill_chunk_tokens = 64,
        .kv_precision = .i8,
    });
    defer eng.deinit();

    // 1. Turn 1: cold prefill, saves checkpoint at 700 in slot 0.
    var c1 = TokenCollector{ .allocator = allocator };
    defer c1.deinit();
    const o1 = try eng.runRequest(.{
        .prompt = &turn1_prompt,
        .max_new_tokens = 10,
        .sampling = .{ .mode = .greedy },
        .think_open_token_id = think_tid,
        .cancel_requested = &cancel_flag,
        .server_stopping = &stop_flag,
        .emitter = c1.emitter(),
    });
    try testing.expectEqual(@as(usize, 0), o1.cached_prompt_tokens);
    try testing.expect(!o1.used_guest_scope);

    // 2. `title-fork`: hits slot 0 (700) and saves fork into slot 1, PRESERVING slot 0 (700)!
    var c_fork = TokenCollector{ .allocator = allocator };
    defer c_fork.deinit();
    const o_fork = try eng.runRequest(.{
        .prompt = &fork_prompt,
        .max_new_tokens = 8,
        .sampling = .{ .mode = .greedy },
        .think_open_token_id = think_tid,
        .cancel_requested = &cancel_flag,
        .server_stopping = &stop_flag,
        .emitter = c_fork.emitter(),
    });
    try testing.expectEqual(@as(usize, 700), o_fork.cached_prompt_tokens);
    try testing.expect(!o_fork.used_guest_scope);
    try testing.expect(eng.statsSnapshot().cached_prefix_slots >= 2);

    // 3. Disjoint `title` with 40-token shared chat header & `max_new_tokens = 16384`:
    //    MUST run in GuestScope (stopping on EOS or small budget) without evicting main cache!
    var c_title = TokenCollector{ .allocator = allocator };
    defer c_title.deinit();
    const o_title = try eng.runRequest(.{
        .prompt = &title_prompt,
        .max_new_tokens = 6,
        .sampling = .{ .mode = .greedy },
        .cancel_requested = &cancel_flag,
        .server_stopping = &stop_flag,
        .emitter = c_title.emitter(),
    });
    try testing.expect(o_title.used_guest_scope);
    try testing.expectEqual(@as(u64, 1), eng.statsSnapshot().guest_requests_served);

    // 3b. Disjoint `title` with `max_new_tokens = 16384` (matching `omp`'s `alwaysSendMaxTokens: true`)
    //     hitting EOS early MUST ALSO stay in GuestScope without evicting main cache!
    {
        var c_title_hi = TokenCollector{ .allocator = allocator };
        defer c_title_hi.deinit();
        const o_title_hi = try eng.runRequest(.{
            .prompt = &title_prompt,
            .max_new_tokens = 16384,
            .eos_token_id = c_title.tokens.items[0],
            .sampling = .{ .mode = .greedy },
            .cancel_requested = &cancel_flag,
            .server_stopping = &stop_flag,
            .emitter = c_title_hi.emitter(),
        });
        try testing.expect(o_title_hi.used_guest_scope);
        try testing.expectEqual(@as(usize, 1), o_title_hi.tokens_emitted);
        try testing.expectEqual(@as(u64, 2), eng.statsSnapshot().guest_requests_served);
    }

    // 4. Turn 2: MUST STILL HIT slot 0 (700) and match cold Turn 2 bit-for-bit!
    var c2 = TokenCollector{ .allocator = allocator };
    defer c2.deinit();
    const o2 = try eng.runRequest(.{
        .prompt = &turn2_prompt,
        .max_new_tokens = 12,
        .sampling = .{ .mode = .greedy },
        .think_open_token_id = think_tid,
        .cancel_requested = &cancel_flag,
        .server_stopping = &stop_flag,
        .emitter = c2.emitter(),
    });
    try testing.expectEqual(@as(usize, 700), o2.cached_prompt_tokens);
    try testing.expect(!o2.used_guest_scope);
    try testing.expectEqualSlices(u32, cold_t2.tokens.items, c2.tokens.items);
    try testing.expectEqual(@as(u64, 2), eng.statsSnapshot().prefix_reuse_hits);
    try testing.expectEqual(@as(u64, 1), eng.statsSnapshot().prefix_reuse_misses);
}

test "SAMPLER-SIMD-TOPK: Bounded SIMD Top-K extraction matches exact full-sort reference across top_k, min_p, top_p, ties, and non-finite guards" {
    const allocator = testing.allocator;
    const gen = refract.generation;

    const RefEntry = struct {
        idx: u32,
        val: f32,
    };
    const refLessThan = struct {
        fn cmp(_: void, a: RefEntry, b: RefEntry) bool {
            if (a.val != b.val) return a.val > b.val;
            return a.idx < b.idx;
        }
    }.cmp;

    // Non-multiple-of-8 length (4103) with deliberate ties, negative/positive dynamic range, and late peaks.
    const vocab_len: usize = 4103;
    const logits = try allocator.alloc(f32, vocab_len);
    defer allocator.free(logits);

    var rng = gen.SplitMix64.init(0x5A11_7091);
    for (logits, 0..) |*v, i| {
        const u = rng.nextUnitF64();
        v.* = @floatCast((u - 0.5) * 18.0);
        if (i % 500 == 17) v.* = 8.25; // exact tie cluster across SIMD lanes
    }
    logits[vocab_len - 1] = 9.5; // peak in scalar tail
    logits[vocab_len - 2] = 8.25; // tie in scalar tail
    logits[3] = 9.5; // lower-ID exact tie with scalar tail peak

    const cases = [_]gen.SamplingConfig{
        .{ .mode = .stochastic, .temperature = 1.0, .top_k = 1, .top_p = 0.95, .min_p = 0.0 },
        .{ .mode = .stochastic, .temperature = 1.0, .top_k = 20, .top_p = 0.95, .min_p = 0.0 },
        .{ .mode = .stochastic, .temperature = 0.7, .top_k = 64, .top_p = 0.9, .min_p = 0.05 },
        .{ .mode = .stochastic, .temperature = 1.3, .top_k = 256, .top_p = 1.0, .min_p = 0.0 },
    };

    var got: std.ArrayList(gen.sampler.SparseProb) = .empty;
    defer got.deinit(allocator);
    const ref_all = try allocator.alloc(RefEntry, vocab_len);
    defer allocator.free(ref_all);
    var ref_probs: std.ArrayList(gen.sampler.SparseProb) = .empty;
    defer ref_probs.deinit(allocator);

    for (cases) |cfg| {
        try gen.sampler.extractFilteredSupport(allocator, logits, cfg, &got);

        for (logits, 0..) |v, i| ref_all[i] = .{ .idx = @intCast(i), .val = v };
        std.mem.sort(RefEntry, ref_all, {}, refLessThan);

        const tk = @min(cfg.top_k.?, vocab_len);
        ref_probs.clearRetainingCapacity();
        const max_f64: f64 = @floatCast(ref_all[0].val);
        const inv_temp: f64 = 1.0 / @as(f64, @floatCast(cfg.temperature));
        var pre_mass: f64 = 0.0;
        for (ref_all[0..tk]) |e| {
            const p = @exp((@as(f64, @floatCast(e.val)) - max_f64) * inv_temp);
            try ref_probs.append(allocator, .{ .idx = e.idx, .p = p });
            pre_mass += p;
        }
        if (cfg.min_p > 0.0 and ref_probs.items.len > 1) {
            const thresh: f64 = @as(f64, @floatCast(cfg.min_p)) * ref_probs.items[0].p;
            var m_keep: usize = 1;
            while (m_keep < ref_probs.items.len and ref_probs.items[m_keep].p >= thresh) : (m_keep += 1) {}
            ref_probs.items.len = m_keep;
            pre_mass = 0.0;
            for (ref_probs.items) |c| pre_mass += c.p;
        }
        if (cfg.top_p < 1.0 and ref_probs.items.len > 1) {
            const tp: f64 = @as(f64, @floatCast(cfg.top_p)) * pre_mass;
            var cdf: f64 = 0.0;
            var p_keep: usize = 0;
            for (ref_probs.items) |c| {
                cdf += c.p;
                p_keep += 1;
                if (cdf >= tp) break;
            }
            ref_probs.items.len = @max(@as(usize, 1), p_keep);
        }
        var norm_sum: f64 = 0.0;
        for (ref_probs.items) |c| norm_sum += c.p;
        for (ref_probs.items) |*c| c.p /= norm_sum;

        try testing.expectEqual(ref_probs.items.len, got.items.len);
        for (ref_probs.items, got.items) |r, g| {
            try testing.expectEqual(r.idx, g.idx);
            try testing.expectApproxEqAbs(r.p, g.p, 1e-12);
        }
    }

    // NonFiniteLogits detection in SIMD body and scalar tail.
    const saved_body = logits[1234];
    logits[1234] = std.math.nan(f32);
    try testing.expectError(error.NonFiniteLogits, gen.sampler.extractFilteredSupport(allocator, logits, cases[1], &got));
    logits[1234] = saved_body;

    const saved_tail = logits[vocab_len - 1];
    logits[vocab_len - 1] = std.math.inf(f32);
    try testing.expectError(error.NonFiniteLogits, gen.sampler.extractFilteredSupport(allocator, logits, cases[1], &got));
    logits[vocab_len - 1] = saved_tail;
}
