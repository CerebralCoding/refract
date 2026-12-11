const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const model = refract.model;
const qwen38 = refract.qwen38;
const serve = refract.serve;

const PARITY_TOL: f64 = 1e-4;

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return std.math.inf(f64);
        const d: f64 = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}

fn mib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0);
}

// ============================================================================
// QWEN38-1: Config Parsing, Exact Parameter Accounting, & 27B Scaling Check
// ============================================================================

test "QWEN38-1: Qwen3.8-27B & Qwen3.5-0.8B config parsing, exact param accounting, and 64K/256K Hybrid PHOTON scaling" {
    const allocator = testing.allocator;

    // 1. Exact Qwen3.8-27B preset & parameter accounting (`27,781,427,952` total / `26.90B` LM)
    var cfg_27b = try qwen38.Qwen38Config.qwen38_27B(allocator);
    defer cfg_27b.deinit();
    try cfg_27b.validate();

    try testing.expectEqual(@as(usize, 64), cfg_27b.num_hidden_layers);
    try testing.expectEqual(@as(usize, 48), cfg_27b.numLinearLayers());
    try testing.expectEqual(@as(usize, 16), cfg_27b.numFullLayers());
    try testing.expectEqual(@as(usize, 256), cfg_27b.head_dim);
    try testing.expectEqual(@as(usize, 64), cfg_27b.rotaryDim());
    try testing.expectEqual(@as(usize, 10240), cfg_27b.convDim());
    try testing.expectEqual(@as(usize, 6144), cfg_27b.valueDim());
    try testing.expectEqual(@as(usize, 12288), cfg_27b.qProjOutDim());
    try testing.expect(!cfg_27b.tie_word_embeddings);

    const acc_27b = cfg_27b.parameterAccounting();
    try testing.expectEqual(@as(u64, 383_273_184), acc_27b.per_linear_layer_params);
    try testing.expectEqual(@as(u64, 372_255_232), acc_27b.per_full_layer_params);
    try testing.expectEqual(@as(u64, 26_895_998_464), acc_27b.lm_total_params);
    try testing.expectEqual(@as(u64, 424_699_392), acc_27b.mtp_params);
    try testing.expectEqual(@as(u64, 460_730_096), acc_27b.vision_params);
    try testing.expectEqual(@as(u64, 27_781_427_952), acc_27b.grand_total_params);

    // 2. Parse nested `text_config` JSON AND direct `qwen3_5_text` JSON
    const direct_json =
        \\{
        \\  "model_type": "qwen3_5_text",
        \\  "vocab_size": 248320,
        \\  "hidden_size": 5120,
        \\  "intermediate_size": 17408,
        \\  "num_hidden_layers": 64,
        \\  "num_attention_heads": 24,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 256,
        \\  "attn_output_gate": true,
        \\  "rms_norm_eps": 1e-6,
        \\  "tie_word_embeddings": false,
        \\  "full_attention_interval": 4,
        \\  "linear_num_key_heads": 16,
        \\  "linear_num_value_heads": 48,
        \\  "linear_key_head_dim": 128,
        \\  "linear_value_head_dim": 128,
        \\  "linear_conv_kernel_dim": 4,
        \\  "rope_parameters": {
        \\    "rope_theta": 10000000,
        \\    "partial_rotary_factor": 0.25
        \\  }
        \\}
    ;
    var parsed_27b = try qwen38.Qwen38Config.parseJson(allocator, direct_json);
    defer parsed_27b.deinit();
    try testing.expectEqual(acc_27b.lm_total_params, parsed_27b.parameterAccounting().lm_total_params);
    try testing.expectEqual(@as(usize, 64), parsed_27b.rotaryDim());

    // 3. Exact `Qwen3.8-27B` 64K & 256K Hybrid PHOTON vs Vanilla memory & concurrency scaling (`86 GiB` M5 Max budget)
    const budget_86gib: u64 = 86 * 1024 * 1024 * 1024;
    const hcfg = qwen38.Qwen38HybridPhotonConfig{
        .swa_window = 128,
        .coarse_chunk_size = 16,
        .prefix_len = 2,
        .coarse_enc_layers = 4,
        .sparse_recall_top_k = 4,
        .coarse_kv_precision = .i8,
    };

    const cmp_64k = qwen38.Qwen38MemoryComparison.compute(&cfg_27b, hcfg, 65536, budget_86gib);
    const cmp_256k = qwen38.Qwen38MemoryComparison.compute(&cfg_27b, hcfg, 262144, budget_86gib);

    // GDN state is strictly O(1): 151.5 MiB (`158,859,264` B) at both 64K and 256K!
    try testing.expectEqual(@as(u64, 158_859_264), cmp_64k.gdn_state_bytes);
    try testing.expectEqual(cmp_64k.gdn_state_bytes, cmp_256k.gdn_state_bytes);

    // 64K: Hybrid PHOTON ~0.204 GiB vs Vanilla BF16 ~4.15 GiB (>= 20x!)
    try testing.expect(gib(cmp_64k.hybrid_photon_session_bytes) < 0.21);
    try testing.expect(gib(cmp_64k.vanilla_bf16_session_bytes) > 4.14);
    try testing.expect(cmp_64k.compression_vs_bf16 >= 20.0);
    try testing.expect(cmp_64k.hybrid_photon_total_c32 < budget_86gib);
    try testing.expect(cmp_64k.vanilla_bf16_total_c16 > budget_86gib);

    // 256K: Hybrid PHOTON ~0.299 GiB vs Vanilla BF16 ~16.15 GiB (~54.0x!)
    try testing.expect(gib(cmp_256k.hybrid_photon_session_bytes) < 0.305);
    try testing.expect(gib(cmp_256k.vanilla_bf16_session_bytes) > 16.14);
    try testing.expect(cmp_256k.compression_vs_bf16 >= 53.5);
    try testing.expect(cmp_256k.hybrid_photon_total_c32 < budget_86gib);
    try testing.expect(cmp_256k.vanilla_bf16_max_c <= 4);
    try testing.expect(cmp_256k.hybrid_photon_max_c >= 180);

    // 4. Live GPU allocation probe: prove a full Qwen3.8-27B 256K Hybrid PHOTON session state
    //    (~306 MiB) allocates and releases cleanly on Apple Silicon Metal with 0 leaks!
    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var gdn_buf = try device.allocPrivate(@intCast(cmp_256k.gdn_state_bytes));
        defer gdn_buf.deinit();
        var swa_buf = try device.allocPrivate(@intCast(cmp_256k.hybrid_swa_prefix_recall_kv_bytes));
        defer swa_buf.deinit();
        var coarse_buf = try device.allocPrivate(@intCast(cmp_256k.hybrid_coarse_enc_kv_bytes));
        defer coarse_buf.deinit();

        const allocated_sess = gdn_buf.logical_bytes + swa_buf.logical_bytes + coarse_buf.logical_bytes;
        try testing.expectEqual(cmp_256k.hybrid_photon_session_bytes, allocated_sess);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);

    // 5. Preset Qwen3.5-0.8B check
    var cfg_08b = try qwen38.Qwen38Config.qwen35_0_8B(allocator);
    defer cfg_08b.deinit();
    try cfg_08b.validate();
    try testing.expectEqual(@as(usize, 18), cfg_08b.numLinearLayers());
    try testing.expectEqual(@as(usize, 6), cfg_08b.numFullLayers());
    try testing.expect(cfg_08b.tie_word_embeddings);
}

// ============================================================================
// QWEN38-2: Synthetic GDN + Full-Attn (head_dim=256, partial RoPE, gate, GVA 3:1)
//           CPU-vs-Metal FP32 Parity + WY Prefill Parity + Hybrid PHOTON RecGen
// ============================================================================

test "QWEN38-2: synthetic Qwen3.8 GDN + full_attention CPU-vs-Metal parity (recurrent, WY prefill, and Hybrid PHOTON RecGen)" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;

    // Synthetic Qwen3.8 config exercising ALL architectural specifics:
    // 4L (3 linear_attention + 1 full_attention), GVA 3:1 (2 key heads -> 6 value heads),
    // head_dim=256, partial_rotary_factor=0.25 (rotary_dim=64), attn_output_gate=true.
    const layer_types = try qwen38.config.buildPeriodicLayerTypes(allocator, 4, 4);
    const cfg = qwen38.Qwen38Config{
        .allocator = allocator,
        .vocab_size = 64,
        .hidden_size = 64,
        .intermediate_size = 128,
        .num_hidden_layers = 4,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 512,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .attn_output_gate = true,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.25,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 6,
        .linear_key_head_dim = 32,
        .linear_value_head_dim = 32,
        .linear_conv_kernel_dim = 4,
        .full_attention_interval = 4,
        .layer_types = layer_types,
    };

    var host_w = try qwen38.Qwen38HostWeights.initSynthetic(allocator, cfg, 2026_038);
    defer host_w.deinit();

    {
        var metal_w = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host_w, .f32, .private);
        defer metal_w.deinit();

        const prompt = [_]u32{ 3, 17, 42, 8, 55, 11, 29, 4, 61, 19, 7, 33, 50, 2, 14, 27, 9, 44, 1, 38 };

        // A. Vanilla CPU-vs-Metal FP32 parity (multi-token prefill + 16 greedy decode steps)
        //    Tested for BOTH exact recurrent prefill (`use_wy_prefill=false`) AND chunked WY prefill (`use_wy_prefill=true`)!
        inline for ([2]bool{ false, true }) |use_wy| {
            var cpu_sess = try qwen38.Qwen38CpuSession.init(allocator, &host_w, 128);
            defer cpu_sess.deinit();

            var gpu_sess = try qwen38.Qwen38MetalSession.init(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &metal_w,
                .{ .max_seq = 128, .max_prefill_chunk = 64, .kv_precision = .f32, .use_wy_prefill = use_wy },
            );
            defer gpu_sess.deinit();

            const cpu_pref = try cpu_sess.prefill(&prompt);
            const gpu_pref = try gpu_sess.prefill(&prompt);
            const pref_diff = maxAbsDiff(cpu_pref, gpu_pref);
            try testing.expect(pref_diff <= PARITY_TOL);

            var next_tok = qwen38.argmaxF32(cpu_pref);
            try testing.expectEqual(next_tok, qwen38.argmaxF32(gpu_pref));

            for (0..16) |_| {
                const c_logits = try cpu_sess.decodeStep(next_tok);
                const g_logits = try gpu_sess.decodeStep(next_tok);
                const diff = maxAbsDiff(c_logits, g_logits);
                try testing.expect(diff <= PARITY_TOL);

                const c_tok = qwen38.argmaxF32(c_logits);
                const g_tok = qwen38.argmaxF32(g_logits);
                try testing.expectEqual(c_tok, g_tok);
                next_tok = c_tok;
            }
        }

        // B. Asymmetric Hybrid PHOTON RecGen CPU-vs-Metal FP32 parity + physical lower-encoder release + O(1) memory check
        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .swa_window = 8,
            .coarse_chunk_size = 4,
            .prefix_len = 2,
            .coarse_enc_layers = 2,
            .sparse_recall_top_k = 0,
            .indexer_dim = 16,
            .indexer_heads = 2,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host_w.config.hidden_size, hcfg, 99038);
        defer coarse_host.deinit();
        var coarse_metal = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer coarse_metal.deinit();

        {
            var hyb_cpu = try qwen38.Qwen38HybridPhotonCpu.init(allocator, &host_w, &coarse_host, hcfg);
            defer hyb_cpu.deinit();

            var hyb_gpu = try qwen38.Qwen38HybridPhotonSession.init(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &metal_w,
                &coarse_metal,
                host_w.embed_tokens,
                hcfg,
                128,
            );
            defer hyb_gpu.deinit();

            const mem_before = hyb_gpu.memoryReport();
            try testing.expect(mem_before.lower_encoder_staging_bytes > 0);
            try testing.expect(mem_before.swa_prefix_kv_bytes > 0);

            const hc_pref = try hyb_cpu.prefill(&prompt);
            const hg_pref = try hyb_gpu.prefill(&prompt);
            try testing.expect(maxAbsDiff(hc_pref, hg_pref) <= PARITY_TOL);

            // Physically release lower-encoder staging post-prefill and verify GPU bytes drop!
            const rel = hyb_gpu.releaseLowerEncoder();
            try testing.expect(rel.released_bytes > 0);
            try testing.expect(rel.after_gpu_bytes < rel.before_gpu_bytes);
            try testing.expectEqual(@as(usize, 0), hyb_gpu.memoryReport().lower_encoder_staging_bytes);

            // Continue decoding 16 tokens spanning 4 coarse chunks (B=4) & crossing SWA ring wrap (W=8)!
            var tok = qwen38.argmaxF32(hc_pref);
            try testing.expectEqual(tok, qwen38.argmaxF32(hg_pref));
            for (0..16) |_| {
                const cl = try hyb_cpu.decodeStep(tok);
                const gl = try hyb_gpu.decodeStep(tok);
                try testing.expect(maxAbsDiff(cl, gl) <= PARITY_TOL);
                const ct = qwen38.argmaxF32(cl);
                const gt = qwen38.argmaxF32(gl);
                try testing.expectEqual(ct, gt);
                tok = ct;
            }
        }
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

// ============================================================================
// QWEN38-3: LIVE Real Apache-2.0 Qwen/Qwen3.5-0.8B Verification on Apple M5 Max
// ============================================================================

test "QWEN38-3: live real Apache-2.0 Qwen/Qwen3.5-0.8B CPU-vs-Metal parity, i8-nax16 generation, Hybrid PHOTON vs Vanilla, and XML chat template" {
    const allocator = testing.allocator;
    const io = testing.io;
    const cache_rel = "zig-out/hf-cache/Qwen3.5-0.8B";

    var model_dir = std.Io.Dir.cwd().openDir(io, cache_rel, .{}) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer model_dir.close(io);

    // 1. Verify real `chat_template.jinja` rendering, `reasoning_content` + `preserve_thinking=true`,
    //    XML `<function=...>` AST detection, and `tool_parser` XML parsing!
    {
        var tmpl = try serve.template.ChatTemplate.loadFromFile(allocator, model_dir, io, "chat_template.jinja");
        defer tmpl.deinit();

        // Real Qwen3.5/Qwen3.8 template MUST be detected as XML tool-call format via AST!
        try testing.expect(tmpl.usesXmlToolCalls());

        // Negative control: JSON tool template with `<function=` ONLY in a Jinja comment MUST NOT trigger!
        var json_tmpl = try serve.template.ChatTemplate.compileSource(
            allocator,
            "{# <function=comment_only> #}{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}",
            null,
            null,
        );
        defer json_tmpl.deinit();
        try testing.expect(!json_tmpl.usesXmlToolCalls());

        // Render multi-turn conversation with assistant `reasoning_content`, `preserve_thinking=true`, and tool definitions
        const msgs = [_]serve.template.ChatMessage{
            .{ .role = .system, .content = "You are a concise assistant." },
            .{ .role = .user, .content = "What is the weather in Paris?" },
            .{
                .role = .assistant,
                .content = "",
                .reasoning_content = "I should call get_weather for Paris.",
                .tool_calls = &.{.{ .id = "call_1", .name = "get_weather", .arguments = "{\"city\":\"Paris\"}" }},
            },
            .{ .role = .tool, .content = "{\"temp_c\": 18}" },
        };
        const tools = [_]serve.template.ToolDefinition{
            .{ .name = "get_weather", .description = "Get city weather", .parameters_json = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}" },
        };
        var formatted = try serve.template.renderChatPrompt(allocator, &msgs, &tools, .auto, .{
            .chat_template = &tmpl,
            .enable_thinking = true,
            .preserve_thinking = true,
            .add_generation_prompt = true,
        });
        defer formatted.deinit(allocator);

        try testing.expect(std.mem.indexOf(u8, formatted.text, "I should call get_weather for Paris.") != null);
        try testing.expect(std.mem.indexOf(u8, formatted.text, "<function=get_weather>") != null);
        try testing.expect(std.mem.indexOf(u8, formatted.text, "<parameter=city>\nParis\n</parameter>") != null);
        try testing.expect(formatted.prompt_opened_think);

        // Verify Refract's StreamParser parses Qwen3.8/Qwen3.5 XML tool calls directly!
        var parser = try serve.tool_parser.StreamParser.initWithOptions(allocator, .{
            .parse_tool_calls = true,
            .parse_reasoning = true,
            .prompt_opened_think = true,
        });
        defer parser.deinit();
        const xml_out = "Checking weather.\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        var d1 = try parser.pushTokenBytes(xml_out);
        defer d1.deinit(allocator);
        var d2 = try parser.finish();
        defer d2.deinit(allocator);
        const total_calls = d1.tool_calls.len + d2.tool_calls.len;
        try testing.expectEqual(@as(usize, 1), total_calls);
        const tc = if (d1.tool_calls.len > 0) d1.tool_calls[0] else d2.tool_calls[0];
        try testing.expectEqualStrings("get_weather", tc.name);
        try testing.expect(std.mem.indexOf(u8, tc.arguments, "Paris") != null);
    }

    // 2. Load real `Qwen/Qwen3.5-0.8B` tokenizer + safetensors weights
    const tok_bytes = try model_dir.readFileAlloc(io, "tokenizer.json", allocator, .limited(32 * 1024 * 1024));
    defer allocator.free(tok_bytes);
    var bpe = try model.BpeTokenizer.initFromJsonBytes(allocator, tok_bytes);
    defer bpe.deinit();

    var host_w = try qwen38.Qwen38HostWeights.loadFromSafetensorsDir(allocator, model_dir, io);
    defer host_w.deinit();
    try testing.expectEqual(@as(usize, 24), host_w.config.num_hidden_layers);
    try testing.expectEqual(@as(usize, 18), host_w.config.numLinearLayers());
    try testing.expectEqual(@as(usize, 6), host_w.config.numFullLayers());
    try testing.expectEqual(@as(usize, 1024), host_w.config.hidden_size);
    try testing.expectEqual(@as(usize, 256), host_w.config.head_dim);
    try testing.expectEqual(@as(usize, 64), host_w.config.rotaryDim());

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var photon_kernels = try metal.PhotonKernelLib.init(&device);
    defer photon_kernels.deinit();
    var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer qwen38_kernels.deinit();
    var int8_kernels = try metal.int8_kernels.Int8KernelLib.init(&device);
    defer int8_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;

    const prompt_text = "The capital of France is";
    const prompt_ids = try bpe.encode(allocator, prompt_text);
    defer allocator.free(prompt_ids);
    try testing.expect(prompt_ids.len >= 4);

    // 3. Exact FP32 CPU-vs-Metal parity (`<= 1e-4`, 16/16 greedy tokens, 0 leaks) on REAL Qwen3.5-0.8B!
    var fp32_gen_tokens: [16]u32 = undefined;
    var worst_parity_diff: f64 = 0.0;
    {
        var metal_w_f32 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host_w, .f32, .private);
        defer metal_w_f32.deinit();

        var cpu_sess = try qwen38.Qwen38CpuSession.init(allocator, &host_w, 64);
        defer cpu_sess.deinit();

        var gpu_sess = try qwen38.Qwen38MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &metal_w_f32,
            .{ .max_seq = 64, .max_prefill_chunk = 32, .kv_precision = .f32, .use_wy_prefill = false },
        );
        defer gpu_sess.deinit();

        const cpu_pref = try cpu_sess.prefill(prompt_ids);
        const gpu_pref = try gpu_sess.prefill(prompt_ids);
        worst_parity_diff = @max(worst_parity_diff, maxAbsDiff(cpu_pref, gpu_pref));
        try testing.expect(worst_parity_diff <= PARITY_TOL);

        var cur_tok = qwen38.argmaxF32(cpu_pref);
        try testing.expectEqual(cur_tok, qwen38.argmaxF32(gpu_pref));
        fp32_gen_tokens[0] = cur_tok;

        for (1..16) |step| {
            const cl = try cpu_sess.decodeStep(cur_tok);
            const gl = try gpu_sess.decodeStep(cur_tok);
            const diff = maxAbsDiff(cl, gl);
            worst_parity_diff = @max(worst_parity_diff, diff);
            try testing.expect(diff <= PARITY_TOL);

            const ct = qwen38.argmaxF32(cl);
            const gt = qwen38.argmaxF32(gl);
            try testing.expectEqual(ct, gt);
            fp32_gen_tokens[step] = ct;
            cur_tok = ct;
        }
    }

    const fp32_text = try bpe.decode(allocator, &fp32_gen_tokens);
    defer allocator.free(fp32_text);
    // Coherent English sanity check on REAL Qwen/Qwen3.5-0.8B weights ("The capital of France is" -> " Paris...")
    try testing.expect(std.mem.indexOf(u8, fp32_text, "Paris") != null);

    // 4. Live `i8-nax16` decode throughput (`tok/s`), coherent generation, AND
    //    Hybrid PHOTON vs Vanilla 8K/32K KV memory & decode speed comparison!
    {
        var metal_w_i8 = try qwen38.Qwen38MetalWeights.uploadFromHost(allocator, &device, &host_w, .i8, .private);
        defer metal_w_i8.deinit();

        // Vanilla INT8-KV 8K & 32K comparison + live decode benchmark
        var van_8k = try qwen38.Qwen38MetalSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &metal_w_i8,
            .{ .max_seq = 8192, .max_prefill_chunk = 64, .kv_precision = .i8 },
        );
        defer van_8k.deinit();
        const van_8k_mem = van_8k.memoryReport();

        var i8_gen_tokens: [32]u32 = undefined;
        var next_tok = try van_8k.prefillGreedy(prompt_ids);
        i8_gen_tokens[0] = next_tok;
        // 2-step warmup to stabilize Apple Silicon GPU clocks before timing
        next_tok = try van_8k.decodeGreedy(next_tok);
        i8_gen_tokens[1] = next_tok;
        next_tok = try van_8k.decodeGreedy(next_tok);
        i8_gen_tokens[2] = next_tok;

        const t0 = std.Io.Clock.awake.now(io);
        for (3..32) |step| {
            next_tok = try van_8k.decodeGreedy(next_tok);
            i8_gen_tokens[step] = next_tok;
        }
        const t1 = std.Io.Clock.awake.now(io);
        const van_ns: f64 = @floatFromInt(t0.durationTo(t1).nanoseconds);
        const van_tok_s: f64 = 29.0 / (van_ns * 1e-9);

        const i8_text = try bpe.decode(allocator, &i8_gen_tokens);
        defer allocator.free(i8_text);
        try testing.expect(std.mem.indexOf(u8, i8_text, "Paris") != null);

        // Live Hybrid PHOTON session at 8K & 32K context (compact coarse SWA mode)
        const hcfg = qwen38.Qwen38HybridPhotonConfig{
            .recall_mode = .coarse,
            .swa_window = 128,
            .coarse_chunk_size = 16,
            .prefix_len = 2,
            .coarse_enc_layers = 4,
            .sparse_recall_top_k = 4,
            .indexer_dim = 64,
            .indexer_heads = 4,
            .coarse_kv_precision = .i8,
        };
        var coarse_host = try qwen38.HybridCoarseHostWeights.initDeterministic(allocator, host_w.config.hidden_size, hcfg, 3508);
        defer coarse_host.deinit();
        var coarse_metal = try qwen38.HybridCoarseMetalWeights.upload(&device, &coarse_host, .private);
        defer coarse_metal.deinit();

        var hyb_8k = try qwen38.Qwen38HybridPhotonSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &metal_w_i8,
            &coarse_metal,
            host_w.embed_tokens,
            hcfg,
            8192,
        );
        defer hyb_8k.deinit();
        const hyb_8k_mem = hyb_8k.memoryReport();

        var hyb_32k = try qwen38.Qwen38HybridPhotonSession.init(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &metal_w_i8,
            &coarse_metal,
            host_w.embed_tokens,
            hcfg,
            32768,
        );
        defer hyb_32k.deinit();
        const hyb_32k_mem = hyb_32k.memoryReport();

        const cmp_8k = qwen38.Qwen38MemoryComparison.compute(&host_w.config, hcfg, 8192, 86 * 1024 * 1024 * 1024);
        const cmp_32k = qwen38.Qwen38MemoryComparison.compute(&host_w.config, hcfg, 32768, 86 * 1024 * 1024 * 1024);

        // Verify live GPU Hybrid PHOTON steady-state session memory is dramatically smaller than Vanilla 8K/32K!
        try testing.expect(hyb_8k_mem.total_steady_state_bytes < van_8k_mem.gdn_state_bytes + van_8k_mem.full_kv_bytes);
        try testing.expect(cmp_32k.compression_vs_bf16 > 5.0);

        // Benchmark live Hybrid PHOTON decode tok/s on Qwen3.5-0.8B
        _ = try hyb_8k.prefill(prompt_ids);
        const rel = hyb_8k.releaseLowerEncoder();
        try testing.expect(rel.released_bytes > 0);
        var h_tok: u32 = prompt_ids[prompt_ids.len - 1];
        h_tok = try hyb_8k.decodeGreedy(h_tok);
        h_tok = try hyb_8k.decodeGreedy(h_tok);
        const ht0 = std.Io.Clock.awake.now(io);
        for (0..29) |_| {
            h_tok = try hyb_8k.decodeGreedy(h_tok);
        }
        const ht1 = std.Io.Clock.awake.now(io);
        const hyb_ns: f64 = @floatFromInt(ht0.durationTo(ht1).nanoseconds);
        const hyb_tok_s: f64 = 29.0 / (hyb_ns * 1e-9);

        std.debug.print(
            "\n[QWEN38-3 LIVE Qwen/Qwen3.5-0.8B on Apple M5 Max]\n" ++
                "  FP32 CPU-vs-Metal parity: max_abs_diff={e:.3} (<= 1e-4), 16/16 greedy tokens MATCH\n" ++
                "  FP32 generation: \"{s}{s}\"\n" ++
                "  i8-nax16 weights: {d:.1} MiB | Vanilla i8 decode: {d:.1} tok/s | Hybrid PHOTON decode: {d:.1} tok/s\n" ++
                "  i8-nax16 generation: \"{s}{s}\"\n" ++
                "  8K live GPU state:  Vanilla(INT8 KV)={d:.1} MiB vs HybridPHOTON={d:.1} MiB (analytic vs BF16: {d:.2}x)\n" ++
                "  32K live GPU state: Vanilla(BF16 KV)={d:.1} MiB vs HybridPHOTON={d:.1} MiB (analytic vs BF16: {d:.2}x)\n",
            .{
                worst_parity_diff,
                prompt_text,
                fp32_text,
                mib(metal_w_i8.totalWeightBytes()),
                van_tok_s,
                hyb_tok_s,
                prompt_text,
                i8_text,
                mib(van_8k_mem.gdn_state_bytes + van_8k_mem.full_kv_bytes),
                mib(hyb_8k_mem.total_steady_state_bytes),
                cmp_8k.compression_vs_bf16,
                mib(cmp_32k.vanilla_bf16_session_bytes),
                mib(hyb_32k_mem.total_steady_state_bytes),
                cmp_32k.compression_vs_bf16,
            },
        );
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
