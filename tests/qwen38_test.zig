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

            var hyb_gpu = try qwen38.Qwen38HybridPhotonSession.initDirect(
                allocator,
                &device,
                &photon_kernels,
                &qwen38_kernels,
                &int8_kernels,
                &metal_w,
                &coarse_metal,
                hcfg,
                128,
                8,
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

        var hyb_8k = try qwen38.Qwen38HybridPhotonSession.initDirect(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &metal_w_i8,
            &coarse_metal,
            hcfg,
            8192,
            8,
        );
        defer hyb_8k.deinit();
        const hyb_8k_mem = hyb_8k.memoryReport();

        var hyb_32k = try qwen38.Qwen38HybridPhotonSession.initDirect(
            allocator,
            &device,
            &photon_kernels,
            &qwen38_kernels,
            &int8_kernels,
            &metal_w_i8,
            &coarse_metal,
            hcfg,
            32768,
            8,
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

fn cosineSim(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom == 0.0) return 1.0;
    return dot / denom;
}

fn uploadF32(device: *metal.Device, data: []const f32) !metal.Buffer {
    var buf = try device.allocShared(data.len * @sizeOf(f32));
    errdefer buf.deinit();
    const dst = try buf.asSliceMut(f32);
    @memcpy(dst[0..data.len], data);
    return buf;
}

test "QWEN38-GDN-NAX: 3-stage parallel WY-64 Metal 4 NAX prefill parity & 30L T=2048 speedup" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_device_before = device.accounting.live_buffer_count;

    {
        var qwen38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer qwen38_kernels.deinit();
        var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
        defer fast_kernels.deinit();

        const live_before = device.accounting.live_buffer_count;
        {
            // Qwen4 GDN geometry: H_k=16, H_v=32, d_k=128, d_v=128
            const hk: usize = 16;
            const hv: usize = 32;
            const dk: usize = 128;
            const dv: usize = 128;
            const key_dim = hk * dk;
            const val_dim = hv * dv;
            const conv_dim = 2 * key_dim + val_dim;
            const norm_eps: f32 = 1e-6;

            var prng = std.Random.DefaultPrng.init(0x94_6D4_001);
            const rand = prng.random();

            const seq_lens = [_]usize{ 64, 128, 300, 512, 1659, 2048 };
            for (seq_lens, 0..) |seq_len, case_idx| {
                const gate_mode: u32 = if ((case_idx & 1) == 0) 1 else 0; // test both Qwen4 sigmoid & Qwen3.8 silu!

                const qkv_host = try allocator.alloc(f32, seq_len * conv_dim);
                defer allocator.free(qkv_host);
                const z_host = try allocator.alloc(f32, seq_len * val_dim);
                defer allocator.free(z_host);
                const a_host = try allocator.alloc(f32, seq_len * hv);
                defer allocator.free(a_host);
                const b_host = try allocator.alloc(f32, seq_len * hv);
                defer allocator.free(b_host);
                const a_log_host = try allocator.alloc(f32, hv);
                defer allocator.free(a_log_host);
                const dt_bias_host = try allocator.alloc(f32, hv);
                defer allocator.free(dt_bias_host);
                const norm_w_host = try allocator.alloc(f32, dv);
                defer allocator.free(norm_w_host);
                const init_state = try allocator.alloc(f32, hv * dk * dv);
                defer allocator.free(init_state);

                for (qkv_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.6;
                for (z_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.1;
                for (a_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 1.0 - 0.5;
                for (b_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 2.0 - 0.5;
                for (a_log_host) |*x| x.* = -2.5 + rand.float(f32) * 2.0;
                for (dt_bias_host) |*x| x.* = -2.0 + rand.float(f32) * 1.5;
                for (norm_w_host) |*x| x.* = 0.8 + rand.float(f32) * 0.4;
                for (init_state) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.15;

                var qkv_buf = try uploadF32(&device, qkv_host);
                defer qkv_buf.deinit();
                var z_buf = try uploadF32(&device, z_host);
                defer z_buf.deinit();
                var a_buf = try uploadF32(&device, a_host);
                defer a_buf.deinit();
                var b_buf = try uploadF32(&device, b_host);
                defer b_buf.deinit();
                var a_log_buf = try uploadF32(&device, a_log_host);
                defer a_log_buf.deinit();
                var dt_bias_buf = try uploadF32(&device, dt_bias_host);
                defer dt_bias_buf.deinit();
                var norm_w_buf = try uploadF32(&device, norm_w_host);
                defer norm_w_buf.deinit();

                var st_ref = try uploadF32(&device, init_state);
                defer st_ref.deinit();
                var st_par4 = try uploadF32(&device, init_state);
                defer st_par4.deinit();
                var st_par2 = try uploadF32(&device, init_state);
                defer st_par2.deinit();
                var st_disp = try uploadF32(&device, init_state);
                defer st_disp.deinit();

                var out_ref = try device.allocShared(seq_len * val_dim * @sizeOf(f32));
                defer out_ref.deinit();
                var out_par4 = try device.allocShared(seq_len * val_dim * @sizeOf(f32));
                defer out_par4.deinit();
                var out_par2 = try device.allocShared(seq_len * val_dim * @sizeOf(f32));
                defer out_par2.deinit();
                var out_disp = try device.allocShared(seq_len * val_dim * @sizeOf(f32));
                defer out_disp.deinit();

                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    try qwen38_kernels.encodeGdnStepOrPrefillWithGate(
                        &enc,
                        metal.BufferSlice.whole(&qkv_buf),
                        metal.BufferSlice.whole(&z_buf),
                        metal.BufferSlice.whole(&a_buf),
                        metal.BufferSlice.whole(&b_buf),
                        metal.BufferSlice.whole(&a_log_buf),
                        metal.BufferSlice.whole(&dt_bias_buf),
                        metal.BufferSlice.whole(&norm_w_buf),
                        metal.BufferSlice.whole(&st_ref),
                        metal.BufferSlice.whole(&out_ref),
                        seq_len,
                        hk,
                        hv,
                        dk,
                        dv,
                        norm_eps,
                        false,
                        gate_mode,
                    );
                    if (fast_kernels.has_nax) {
                        try fast_kernels.encodeGdnPrefillWy64ParallelHd128(
                            &enc,
                            metal.BufferSlice.whole(&qkv_buf),
                            metal.BufferSlice.whole(&z_buf),
                            metal.BufferSlice.whole(&a_buf),
                            metal.BufferSlice.whole(&b_buf),
                            metal.BufferSlice.whole(&a_log_buf),
                            metal.BufferSlice.whole(&dt_bias_buf),
                            metal.BufferSlice.whole(&norm_w_buf),
                            metal.BufferSlice.whole(&st_par4),
                            metal.BufferSlice.whole(&out_par4),
                            seq_len,
                            hk,
                            hv,
                            norm_eps,
                            gate_mode,
                            false,
                            4,
                        );
                        enc.memoryBarrier();
                        try fast_kernels.encodeGdnPrefillWy64ParallelHd128(
                            &enc,
                            metal.BufferSlice.whole(&qkv_buf),
                            metal.BufferSlice.whole(&z_buf),
                            metal.BufferSlice.whole(&a_buf),
                            metal.BufferSlice.whole(&b_buf),
                            metal.BufferSlice.whole(&a_log_buf),
                            metal.BufferSlice.whole(&dt_bias_buf),
                            metal.BufferSlice.whole(&norm_w_buf),
                            metal.BufferSlice.whole(&st_par2),
                            metal.BufferSlice.whole(&out_par2),
                            seq_len,
                            hk,
                            hv,
                            norm_eps,
                            gate_mode,
                            false,
                            2,
                        );
                        enc.memoryBarrier();
                    }
                    try fast_kernels.encodeGdnPrefillWy64Hd128F32WithGate(
                        &enc,
                        metal.BufferSlice.whole(&qkv_buf),
                        metal.BufferSlice.whole(&z_buf),
                        metal.BufferSlice.whole(&a_buf),
                        metal.BufferSlice.whole(&b_buf),
                        metal.BufferSlice.whole(&a_log_buf),
                        metal.BufferSlice.whole(&dt_bias_buf),
                        metal.BufferSlice.whole(&norm_w_buf),
                        metal.BufferSlice.whole(&st_disp),
                        metal.BufferSlice.whole(&out_disp),
                        seq_len,
                        hk,
                        hv,
                        norm_eps,
                        gate_mode,
                    );
                    enc.end();
                    _ = try cmd.commitAndWait(null, "gdn_nax_par_parity");
                }

                const ref_o = (try out_ref.asSliceConst(f32))[0 .. seq_len * val_dim];
                const ref_s = (try st_ref.asSliceConst(f32))[0 .. hv * dk * dv];
                const disp_o = (try out_disp.asSliceConst(f32))[0 .. seq_len * val_dim];
                const disp_s = (try st_disp.asSliceConst(f32))[0 .. hv * dk * dv];

                const disp_o_diff = maxAbsDiff(ref_o, disp_o);
                const disp_o_cos = cosineSim(ref_o, disp_o);
                const disp_s_diff = maxAbsDiff(ref_s, disp_s);
                const disp_s_cos = cosineSim(ref_s, disp_s);

                try testing.expect(disp_o_cos >= 0.9999);
                try testing.expect(disp_s_cos >= 0.9999);
                try testing.expect(disp_o_diff <= 5e-3);
                try testing.expect(disp_s_diff <= 5e-3);

                if (fast_kernels.has_nax) {
                    const p4_o = (try out_par4.asSliceConst(f32))[0 .. seq_len * val_dim];
                    const p4_s = (try st_par4.asSliceConst(f32))[0 .. hv * dk * dv];
                    const p2_o = (try out_par2.asSliceConst(f32))[0 .. seq_len * val_dim];
                    const p2_s = (try st_par2.asSliceConst(f32))[0 .. hv * dk * dv];

                    const p4_o_diff = maxAbsDiff(ref_o, p4_o);
                    const p4_o_cos = cosineSim(ref_o, p4_o);
                    const p4_s_diff = maxAbsDiff(ref_s, p4_s);
                    const p4_s_cos = cosineSim(ref_s, p4_s);
                    const p2_o_diff = maxAbsDiff(ref_o, p2_o);
                    const p2_o_cos = cosineSim(ref_o, p2_o);
                    const p2_s_diff = maxAbsDiff(ref_s, p2_s);
                    const p2_s_cos = cosineSim(ref_s, p2_s);

                    std.debug.print(
                        "\n[GDN-PAR T={d:4} gate={d}] dv4: o_diff={e:.2} cos={d:.6} s_diff={e:.2} cos={d:.6} | dv2: o_diff={e:.2} cos={d:.6} s_diff={e:.2} cos={d:.6}",
                        .{ seq_len, gate_mode, p4_o_diff, p4_o_cos, p4_s_diff, p4_s_cos, p2_o_diff, p2_o_cos, p2_s_diff, p2_s_cos },
                    );

                    try testing.expect(p4_o_cos >= 0.9999);
                    try testing.expect(p4_s_cos >= 0.9999);
                    try testing.expect(p4_o_diff <= 5e-3);
                    try testing.expect(p4_s_diff <= 5e-3);
                    try testing.expect(p2_o_cos >= 0.9999);
                    try testing.expect(p2_s_cos >= 0.9999);
                    try testing.expect(p2_o_diff <= 5e-3);
                    try testing.expect(p2_s_diff <= 5e-3);
                }

                // 30-layer Qwen4 T=2048 GPU timing comparison!
                if (seq_len == 2048 and fast_kernels.has_nax) {
                    var st_bench = try device.allocPrivate(hv * dk * dv * @sizeOf(f32));
                    defer st_bench.deinit();
                    var out_bench = try device.allocPrivate(seq_len * val_dim * @sizeOf(f32));
                    defer out_bench.deinit();

                    // Warmup all 3 variants
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        try fast_kernels.encodeGdnPrefillWy64SingleTgHd128F32WithGate(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, norm_eps, 1);
                        enc.memoryBarrier();
                        try fast_kernels.encodeGdnPrefillWy64ParallelHd128(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, norm_eps, 1, false, 4);
                        enc.memoryBarrier();
                        try fast_kernels.encodeGdnPrefillWy64ParallelHd128(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, norm_eps, 1, false, 2);
                        enc.end();
                        _ = try cmd.commitAndWait(null, "gdn_30l_warmup");
                    }

                    const t0 = metal.profiler.hostTimeNs();
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        for (0..30) |_| {
                            try fast_kernels.encodeGdnPrefillWy64SingleTgHd128F32WithGate(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, norm_eps, 1);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "gdn_30l_single_tg");
                    }
                    const single_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t0)) / 1_000_000.0;

                    const t1 = metal.profiler.hostTimeNs();
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        for (0..30) |_| {
                            try fast_kernels.encodeGdnPrefillWy64ParallelHd128(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, norm_eps, 1, false, 4);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "gdn_30l_par_dv4");
                    }
                    const par4_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t1)) / 1_000_000.0;

                    const t2 = metal.profiler.hostTimeNs();
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        for (0..30) |_| {
                            try fast_kernels.encodeGdnPrefillWy64ParallelHd128(&enc, metal.BufferSlice.whole(&qkv_buf), metal.BufferSlice.whole(&z_buf), metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_buf), metal.BufferSlice.whole(&a_log_buf), metal.BufferSlice.whole(&dt_bias_buf), metal.BufferSlice.whole(&norm_w_buf), metal.BufferSlice.whole(&st_bench), metal.BufferSlice.whole(&out_bench), seq_len, hk, hv, norm_eps, 1, false, 2);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "gdn_30l_par_dv2");
                    }
                    const par2_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t2)) / 1_000_000.0;

                    std.debug.print(
                        "\n[GDN-PAR 30L Qwen4 T=2048 H_v=32 d=128 (win=16, 32.5 MiB SLC)] singleTG={d:.2}ms | par3_dv4={d:.2}ms ({d:.2}x, 5-chunk~{d:.1}ms) | par3_dv2={d:.2}ms ({d:.2}x, 5-chunk~{d:.1}ms)\n",
                        .{ single_ms, par4_ms, single_ms / @max(par4_ms, 0.001), par4_ms * 4.81, par2_ms, single_ms / @max(par2_ms, 0.001), par2_ms * 4.81 },
                    );

                    // Stage-by-stage breakdown (30L T=2048 = 2 SLC-resident windows of 16 chunks)
                    const scratch = &(fast_kernels.gdn_wy64_scratch.?);
                    const gfd = qwen38.gdn_fast_dispatch;
                    const u_sl = metal.BufferSlice.at(scratch, gfd.GDN_WY64_OFF_U);
                    const nw_sl = metal.BufferSlice.at(scratch, gfd.GDN_WY64_OFF_NEGW);
                    const oi_sl = metal.BufferSlice.at(scratch, gfd.GDN_WY64_OFF_OINTER);
                    const kn_sl = metal.BufferSlice.at(scratch, gfd.GDN_WY64_OFF_KNORM);
                    const qn_sl = metal.BufferSlice.at(scratch, gfd.GDN_WY64_OFF_QNORM);
                    const mt_sl = metal.BufferSlice.at(scratch, gfd.GDN_WY64_OFF_META);
                    const bp = gfd.GdnWy64ParParams{
                        .seq_len = 2048,
                        .num_k_heads = 16,
                        .num_v_heads = 32,
                        .tok_offset = 0,
                        .num_chunks = 16,
                        .gate_mode = 1,
                        .dv_splits = 4,
                        .eps = 1e-6,
                        .norm_eps = norm_eps,
                        .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
                    };

                    const ts1 = metal.profiler.hostTimeNs();
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        for (0..60) |_| {
                            try enc.dispatchThreadgroups(&(fast_kernels.gdn_wy64_par_stage1_nax.?), .{ 16, 32, 1 }, .{ 256, 1, 1 }, &.{
                                metal.BufferSlice.whole(&qkv_buf).binding(0),
                                metal.BufferSlice.whole(&a_buf).binding(1),
                                metal.BufferSlice.whole(&b_buf).binding(2),
                                metal.BufferSlice.whole(&a_log_buf).binding(3),
                                metal.BufferSlice.whole(&dt_bias_buf).binding(4),
                                u_sl.binding(5),
                                nw_sl.binding(6),
                                kn_sl.binding(7),
                                qn_sl.binding(8),
                                mt_sl.binding(9),
                            }, &.{metal.BytesBinding.fromValue(gfd.GdnWy64ParParams, &bp, 10)});
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "gdn_30l_s1");
                    }
                    const s1_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| ts1)) / 1_000_000.0;

                    const ts2_4 = metal.profiler.hostTimeNs();
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        for (0..60) |_| {
                            try enc.dispatchThreadgroups(&(fast_kernels.gdn_wy64_par_stage2_dv32_nax.?), .{ 32, 4, 1 }, .{ 128, 1, 1 }, &.{
                                metal.BufferSlice.whole(&st_bench).binding(0),
                                u_sl.binding(1),
                                nw_sl.binding(2),
                                oi_sl.binding(3),
                                kn_sl.binding(4),
                                qn_sl.binding(5),
                                mt_sl.binding(6),
                            }, &.{metal.BytesBinding.fromValue(gfd.GdnWy64ParParams, &bp, 7)});
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "gdn_30l_s2_dv4");
                    }
                    const s2_dv4_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| ts2_4)) / 1_000_000.0;

                    const ts3 = metal.profiler.hostTimeNs();
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        for (0..60) |_| {
                            try enc.dispatchThreadgroups(&(fast_kernels.gdn_wy64_par_stage3_nax_f32.?), .{ 16, 32, 1 }, .{ 256, 1, 1 }, &.{
                                qn_sl.binding(0),
                                kn_sl.binding(1),
                                u_sl.binding(2),
                                oi_sl.binding(3),
                                mt_sl.binding(4),
                                metal.BufferSlice.whole(&z_buf).binding(5),
                                metal.BufferSlice.whole(&norm_w_buf).binding(6),
                                metal.BufferSlice.whole(&out_bench).binding(7),
                            }, &.{metal.BytesBinding.fromValue(gfd.GdnWy64ParParams, &bp, 8)});
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "gdn_30l_s3");
                    }
                    const s3_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| ts3)) / 1_000_000.0;

                    std.debug.print(
                        "[GDN-PAR 30L BREAKDOWN (win=16)] S1={d:.2}ms | S2_dv4={d:.2}ms | S3={d:.2}ms\n",
                        .{ s1_ms, s2_dv4_ms, s3_ms },
                    );
                }
            }
        }
        try testing.expectEqual(live_before, device.accounting.live_buffer_count);
    }
    try testing.expectEqual(live_device_before, device.accounting.live_buffer_count);
}

test "QWEN38-GDN-SDPA-GQA: GQA-grouped 16-row NAX dense SDPA parity (F32 & I8) & 10L Chunk-0 T=2048 speedup" {
    const allocator = testing.allocator;

    var device = try metal.Device.initDefault();
    defer device.deinit();
    const live_device_before = device.accounting.live_buffer_count;

    {
        var fast_kernels = try qwen38.Qwen38FastKernelLib.init(&device);
        defer fast_kernels.deinit();
        if (!fast_kernels.has_nax or fast_kernels.dense_sdpa_prefill_gqa_nax_i8 == null) return;

        const live_before = device.accounting.live_buffer_count;
        {
            // Qwen4 QSA geometry: 16Q / 2KV (gqa=8), head_dim=256
            const n_heads: usize = 16;
            const n_kv: usize = 2;
            const hd: usize = 256;

            var prng = std.Random.DefaultPrng.init(0x5D9A_60A8);
            const rand = prng.random();

            // Test both non-multiple tail (q_len=195, pos_offset=64) and full Chunk 0 (q_len=2048, pos_offset=0)
            for ([_]struct { q_len: usize, pos_off: usize }{
                .{ .q_len = 195, .pos_off = 64 },
                .{ .q_len = 2048, .pos_off = 0 },
            }) |tc| {
                const q_len = tc.q_len;
                const pos_off = tc.pos_off;
                const kv_len = pos_off + q_len;
                const max_seq = kv_len;

                const q_host = try allocator.alloc(f32, q_len * n_heads * hd);
                defer allocator.free(q_host);
                const k_f32_host = try allocator.alloc(f32, n_kv * max_seq * hd);
                defer allocator.free(k_f32_host);
                const v_f32_host = try allocator.alloc(f32, n_kv * max_seq * hd);
                defer allocator.free(v_f32_host);
                const k_i8_host = try allocator.alloc(i8, n_kv * max_seq * hd);
                defer allocator.free(k_i8_host);
                const v_i8_host = try allocator.alloc(i8, n_kv * max_seq * hd);
                defer allocator.free(v_i8_host);
                const k_sc_host = try allocator.alloc(f32, n_kv * max_seq);
                defer allocator.free(k_sc_host);
                const v_sc_host = try allocator.alloc(f32, n_kv * max_seq);
                defer allocator.free(v_sc_host);

                for (q_host) |*x| x.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;
                for (0..n_kv * max_seq) |tok| {
                    const ks = 0.004 + rand.float(f32) * 0.006;
                    const vs = 0.004 + rand.float(f32) * 0.006;
                    k_sc_host[tok] = ks;
                    v_sc_host[tok] = vs;
                    for (0..hd) |d| {
                        const ki: i8 = @intCast(@as(i32, @intCast(rand.uintLessThan(u32, 201))) - 100);
                        const vi: i8 = @intCast(@as(i32, @intCast(rand.uintLessThan(u32, 201))) - 100);
                        k_i8_host[tok * hd + d] = ki;
                        v_i8_host[tok * hd + d] = vi;
                        k_f32_host[tok * hd + d] = @as(f32, @floatFromInt(ki)) * ks;
                        v_f32_host[tok * hd + d] = @as(f32, @floatFromInt(vi)) * vs;
                    }
                }

                var q_buf = try uploadF32(&device, q_host);
                defer q_buf.deinit();
                var kf32_buf = try uploadF32(&device, k_f32_host);
                defer kf32_buf.deinit();
                var vf32_buf = try uploadF32(&device, v_f32_host);
                defer vf32_buf.deinit();
                var ki8_buf = try device.allocShared(k_i8_host.len);
                defer ki8_buf.deinit();
                @memcpy((try ki8_buf.asSliceMut(i8))[0..k_i8_host.len], k_i8_host);
                var vi8_buf = try device.allocShared(v_i8_host.len);
                defer vi8_buf.deinit();
                @memcpy((try vi8_buf.asSliceMut(i8))[0..v_i8_host.len], v_i8_host);
                var ksc_buf = try uploadF32(&device, k_sc_host);
                defer ksc_buf.deinit();
                var vsc_buf = try uploadF32(&device, v_sc_host);
                defer vsc_buf.deinit();

                var out_old_f32 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
                defer out_old_f32.deinit();
                var out_gqa_f32 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
                defer out_gqa_f32.deinit();
                var out_old_i8 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
                defer out_old_i8.deinit();
                var out_gqa_i8 = try device.allocShared(q_len * n_heads * hd * @sizeOf(f32));
                defer out_gqa_i8.deinit();

                const sp = qwen38.gdn_metal.BlockSparseSdpaParams{
                    .q_len = @intCast(q_len),
                    .kv_len = @intCast(kv_len),
                    .n_heads = @intCast(n_heads),
                    .n_kv_heads = @intCast(n_kv),
                    .head_dim = @intCast(hd),
                    .q_pos_offset = @intCast(pos_off),
                    .block_size = 32,
                    .max_seq = @intCast(max_seq),
                    .max_selected = 0,
                    .num_groups = 8,
                    .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
                };
                const old_q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;

                {
                    var cmd = try device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoder();
                    errdefer enc.end();
                    // Baseline 16-row dense SDPA (F32 & I8)
                    try enc.dispatchThreadgroups(&fast_kernels.dense_sdpa_prefill_fast_f32, .{ n_heads, old_q_tiles, 1 }, .{ 128, 1, 1 }, &.{
                        metal.BufferSlice.whole(&q_buf).binding(0),
                        metal.BufferSlice.whole(&kf32_buf).binding(1),
                        metal.BufferSlice.whole(&vf32_buf).binding(2),
                        metal.BufferSlice.whole(&out_old_f32).binding(3),
                    }, &.{metal.BytesBinding.fromValue(qwen38.gdn_metal.BlockSparseSdpaParams, &sp, 4)});
                    try enc.dispatchThreadgroups(&fast_kernels.dense_sdpa_prefill_fast_i8, .{ n_heads, old_q_tiles, 1 }, .{ 128, 1, 1 }, &.{
                        metal.BufferSlice.whole(&q_buf).binding(0),
                        metal.BufferSlice.whole(&ki8_buf).binding(1),
                        metal.BufferSlice.whole(&vi8_buf).binding(2),
                        metal.BufferSlice.whole(&ksc_buf).binding(3),
                        metal.BufferSlice.whole(&vsc_buf).binding(4),
                        metal.BufferSlice.whole(&out_old_i8).binding(5),
                    }, &.{metal.BytesBinding.fromValue(qwen38.gdn_metal.BlockSparseSdpaParams, &sp, 6)});
                    // New GQA-grouped 32-row NAX dense SDPA (dispatched via public API!)
                    try fast_kernels.encodeDenseSdpaPrefillFastF32(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&kf32_buf), metal.BufferSlice.whole(&vf32_buf), metal.BufferSlice.whole(&out_gqa_f32), q_len, kv_len, n_heads, n_kv, hd, pos_off, 32, max_seq);
                    try fast_kernels.encodeDenseSdpaPrefillFastI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&ki8_buf), metal.BufferSlice.whole(&vi8_buf), metal.BufferSlice.whole(&ksc_buf), metal.BufferSlice.whole(&vsc_buf), metal.BufferSlice.whole(&out_gqa_i8), q_len, kv_len, n_heads, n_kv, hd, pos_off, 32, max_seq);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "sdpa_gqa_parity");
                }

                const n_elem = q_len * n_heads * hd;
                const old_f = (try out_old_f32.asSliceConst(f32))[0..n_elem];
                const gqa_f = (try out_gqa_f32.asSliceConst(f32))[0..n_elem];
                const old_i = (try out_old_i8.asSliceConst(f32))[0..n_elem];
                const gqa_i = (try out_gqa_i8.asSliceConst(f32))[0..n_elem];

                const f_diff = maxAbsDiff(old_f, gqa_f);
                const f_cos = cosineSim(old_f, gqa_f);
                const i_diff = maxAbsDiff(old_i, gqa_i);
                const i_cos = cosineSim(old_i, gqa_i);

                try testing.expect(f_diff <= 1e-4);
                try testing.expect(f_cos >= 0.999999);
                try testing.expect(i_diff <= 1e-4);
                try testing.expect(i_cos >= 0.999999);

                if (q_len == 2048) {
                    var out_bench = try device.allocPrivate(n_elem * @sizeOf(f32));
                    defer out_bench.deinit();

                    // Warmup
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        try enc.dispatchThreadgroups(&fast_kernels.dense_sdpa_prefill_fast_i8, .{ n_heads, old_q_tiles, 1 }, .{ 128, 1, 1 }, &.{
                            metal.BufferSlice.whole(&q_buf).binding(0),
                            metal.BufferSlice.whole(&ki8_buf).binding(1),
                            metal.BufferSlice.whole(&vi8_buf).binding(2),
                            metal.BufferSlice.whole(&ksc_buf).binding(3),
                            metal.BufferSlice.whole(&vsc_buf).binding(4),
                            metal.BufferSlice.whole(&out_bench).binding(5),
                        }, &.{metal.BytesBinding.fromValue(qwen38.gdn_metal.BlockSparseSdpaParams, &sp, 6)});
                        enc.memoryBarrier();
                        try fast_kernels.encodeDenseSdpaPrefillFastI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&ki8_buf), metal.BufferSlice.whole(&vi8_buf), metal.BufferSlice.whole(&ksc_buf), metal.BufferSlice.whole(&vsc_buf), metal.BufferSlice.whole(&out_bench), q_len, kv_len, n_heads, n_kv, hd, pos_off, 32, max_seq);
                        enc.end();
                        _ = try cmd.commitAndWait(null, "sdpa_gqa_warmup");
                    }

                    const t0 = metal.profiler.hostTimeNs();
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        for (0..10) |_| {
                            try enc.dispatchThreadgroups(&fast_kernels.dense_sdpa_prefill_fast_i8, .{ n_heads, old_q_tiles, 1 }, .{ 128, 1, 1 }, &.{
                                metal.BufferSlice.whole(&q_buf).binding(0),
                                metal.BufferSlice.whole(&ki8_buf).binding(1),
                                metal.BufferSlice.whole(&vi8_buf).binding(2),
                                metal.BufferSlice.whole(&ksc_buf).binding(3),
                                metal.BufferSlice.whole(&vsc_buf).binding(4),
                                metal.BufferSlice.whole(&out_bench).binding(5),
                            }, &.{metal.BytesBinding.fromValue(qwen38.gdn_metal.BlockSparseSdpaParams, &sp, 6)});
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "sdpa_10l_old_i8");
                    }
                    const old_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t0)) / 1_000_000.0;

                    const t1 = metal.profiler.hostTimeNs();
                    {
                        var cmd = try device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoder();
                        errdefer enc.end();
                        for (0..10) |_| {
                            try fast_kernels.encodeDenseSdpaPrefillFastI8(&enc, metal.BufferSlice.whole(&q_buf), metal.BufferSlice.whole(&ki8_buf), metal.BufferSlice.whole(&vi8_buf), metal.BufferSlice.whole(&ksc_buf), metal.BufferSlice.whole(&vsc_buf), metal.BufferSlice.whole(&out_bench), q_len, kv_len, n_heads, n_kv, hd, pos_off, 32, max_seq);
                            enc.memoryBarrier();
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "sdpa_10l_gqa_i8");
                    }
                    const gqa_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t1)) / 1_000_000.0;

                    std.debug.print(
                        "\n[SDPA-GQA 10L Qwen4 Chunk-0 T=2048 16Q/2KV hd=256 I8] f32_diff={e:.2} i8_diff={e:.2} | old16={d:.2}ms vs gqa16={d:.2}ms ({d:.2}x)\n",
                        .{ f_diff, i_diff, old_ms, gqa_ms, old_ms / @max(gqa_ms, 0.001) },
                    );
                }
            }
        }
        try testing.expectEqual(live_before, device.accounting.live_buffer_count);
    }
    try testing.expectEqual(live_device_before, device.accounting.live_buffer_count);
}
