const std = @import("std");
const metal = @import("../metal/mod.zig");
const q = @import("../qwen38/mod.zig");
const runtime = @import("../qwen38/phase8_runtime.zig");
const data = @import("phase8_data.zig");
const score = @import("phase8_score.zig");
const trace = @import("phase8_trace.zig");
const fit = @import("phase8_calibration.zig");
const ev = @import("phase8_evidence.zig");
const retention = @import("phase8_retention.zig");
const contract = @import("phase8_contract.zig");
const lock = @import("phase8_lock.zig");
const eval = @import("phase3_eval.zig");
const model = @import("../model/mod.zig");
const sha = eval.hashBytesHex;
const A = std.mem.Allocator;
const Job = contract.Job;
const Cell = contract.Cell;
const Plan = q.phase8_plan.Plan;
const Session = q.Qwen38HybridPhotonSession;
const now = score.now;
const native_path = "../refract/zig-out/models/qwen38-27b-p3-256k-hint8.rfrt";
const native_hash = "241408526471775de2623712fac47170254e2a317bd7b3c804d5efd5d7a10f46";
const p7_path = "../refract/zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt";
const p7_hash = "c06c66ff0607b505f10a780135eda7dea528a8158fabc71fcdd6747fdcdc2ce5";

const ErrorMetric = struct {
    relative: f64,
    cosine: f64,
    max_abs: f64,
    fn measure(t: []const f32, f: []const f32) !ErrorMetric {
        if (t.len != f.len) return error.BadPair;
        var tt: f64 = 0;
        var ff: f64 = 0;
        var tf: f64 = 0;
        var ee: f64 = 0;
        var mx: f64 = 0;
        for (t, f) |a, b| {
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteState;
            const x: f64 = a;
            const y: f64 = b;
            tt += x * x;
            ff += y * y;
            tf += x * y;
            ee += (x - y) * (x - y);
            mx = @max(mx, @abs(x - y));
        }
        return .{ .relative = ee / (tt + 1e-12), .cosine = tf / @sqrt(tt * ff + 1e-30), .max_abs = mx };
    }
};
const Boundary = struct {
    conv: metal.Buffer,
    ssm: metal.Buffer,
    res: metal.Buffer,
    fn read(s: *Session) !Boundary {
        const g = &s.gdn_pool;
        var conv = try s.device.allocShared(g.conv_buf.?.logical_bytes);
        errdefer conv.deinit();
        var ssm = try s.device.allocShared(g.ssm_bytes);
        errdefer ssm.deinit();
        var res = try s.device.allocShared(s.weights.config.hidden_size * 4);
        errdefer res.deinit();
        var cmd = try s.device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&g.conv_buf.?, 0, &conv, 0, conv.logical_bytes);
        try cmd.encodeBlitCopy(&g.ssm_buf.?, 3 * g.ssm_stride_bytes, &ssm, 0, ssm.logical_bytes);
        try cmd.encodeBlitCopy(&s.hidden_a, (s.last_chunk_len - 1) * res.logical_bytes, &res, 0, res.logical_bytes);
        _ = try cmd.commitAndWait(null, "phase8_boundary");
        return .{ .conv = conv, .ssm = ssm, .res = res };
    }
    fn deinit(b: *Boundary) void {
        b.res.deinit();
        b.ssm.deinit();
        b.conv.deinit();
    }
};
const Delta = struct {
    post_split: ErrorMetric,
    conv: ErrorMetric,
    ssm: ErrorMetric,
    residual: ErrorMetric,
    attention: ErrorMetric,
};
fn diff(t: *const metal.Buffer, f: *const metal.Buffer) !ErrorMetric {
    return ErrorMetric.measure(try t.asSliceConst(f32), try f.asSliceConst(f32));
}
const Result = struct {
    score: score.Score = undefined,
    free: ?score.Greedy = null,
    free_prefill_ns: ?u64 = null,
    free_wall_ns: ?u64 = null,
    free_counts: ?runtime.Counts = null,
    init: score.Sample = undefined,
    post_prefill: score.Sample = undefined,
    final: score.Sample = undefined,
    drained: score.Sample = undefined,
    prefill_ns: u64 = 0,
    selector_ns: u64 = 0,
    selection: []const ev.Span = &.{},
    ranking: ?ev.Selection = null,
    selected_tokens: usize = 0,
    duplicate_mass: usize = 0,
    dropped: usize = 0,
    physical: usize = 0,
    kv_capacity: usize = 0,
    counts: ?runtime.Counts = null,
    teacher: ?score.Score = null,
    boundary: ?Delta = null,
    trace_sha256: ?[64]u8 = null,
    sidecar_sha256: ?[64]u8 = null,
    raw_k_current: ?ErrorMetric = null,
    raw_v_current: ?ErrorMetric = null,
    trace_staging: usize = 0,
};

fn expansion(a: A, s: *Session, run: *runtime.Run, cap: *runtime.Capture, plan: Plan, correction: *fit.Model) !void {
    const d = s.weights.config.hidden_size;
    const k = s.weights.config.kvDim();
    var keys = try s.device.allocShared(plan.middle * k * 4);
    defer keys.deinit();
    var values = try s.device.allocShared(plan.middle * k * 4);
    defer values.deinit();
    const x = try cap.x.asSliceConst(f32);
    const fk = try cap.k.asSliceConst(f32);
    const fv = try cap.v.asSliceConst(f32);
    const out_k = try keys.asSliceMut(f32);
    const out_v = try values.asSliceMut(f32);
    for (0..plan.groups) |m| {
        const i = m * plan.c;
        try correction.predict(x[i * d ..][0 .. plan.c * d], if (i == 0) &.{} else x[(i - 1) * d ..][0..d], if (m == 0) &.{} else fk[(m - 1) * k ..][0..k], if (m == 0) &.{} else fv[(m - 1) * k ..][0..k], fk[m * k ..][0..k], fv[m * k ..][0..k], out_k[i * k ..][0 .. plan.c * k], out_v[i * k ..][0 .. plan.c * k]);
    }
    _ = a;
    try run.install(s, &keys, &values, plan);
}

fn teacher(a: A, s: *Session, run: *runtime.Run, cap: *runtime.Capture, w: data.Window, plan: Plan, comp: *score.Comparison, result: *Result) !Boundary {
    const prompt = w.ids[0..plan.n];
    run.capture = cap;
    try s.prefillNoLogits(prompt[0..plan.head]);
    run.stage = .teacher;
    var at = plan.head;
    while (at < plan.head + plan.middle) {
        const m = @min(s.max_batch_chunk, plan.head + plan.middle - at);
        run.dest = at - plan.head;
        try s.prefillNoLogits(prompt[at..][0..m]);
        at += m;
    }
    var state = try Boundary.read(s);
    errdefer state.deinit();
    run.stage = .fine;
    const first = try s.prefill(prompt[at..]);
    run.stage = .decode;
    result.teacher = try score.score(a, s, w, plan.n, first, comp, true);
    try s.reset();
    run.stage = .fine;
    run.counts = .{};
    run.capture = null;
    return state;
}

fn predict(a: A, io: std.Io, s: *Session, kernel: *q.phase8_pool.Kernel, j: Job, c: Cell, w: data.Window, tok: *const model.BpeTokenizer, comp: *score.Comparison, binary: [64]u8, result: *Result, free: bool) !void {
    const plan = try Plan.init(j.n, c.c, c.tail);
    const cfg = &s.weights.config;
    const d = cfg.hidden_size;
    const k = cfg.kvDim();
    const prompt = w.ids[0..j.n];
    if (free and (j.greedy_budget == 0 or c.oracle() or j.mode != .eval)) return error.UnsupportedGreedy;
    try plan.preflight(cfg.max_position_embeddings, s.max_seq, 512, 0, 0);
    var p = runtime.Run{ .kernel = kernel, .pool = c.pool, .position = c.position, .jump = c.jump, .beta = c.beta, .c = c.c, .log_mass = c.mass };
    s.p8 = &p;
    defer s.p8 = null;
    const need_teacher = j.mode == .trace or c.arm == .teacher_kv or c.arm == .teacher_conv;
    const capture = need_teacher or c.arm == .c;
    if (capture and plan.groups == 0) return error.EmptyTrace;
    const meta = trace.Meta{
        .model = native_hash.*,
        .binary = binary,
        .config = sha(try std.json.Stringify.valueAlloc(a, .{ c.c, c.chunk, c.position, c.jump, c.beta, c.mass, c.pool, c.tail }, .{})),
        .source = w.source,
        .group = w.group,
        .tokens = sha(std.mem.sliceAsBytes(w.ids)),
        .mask = sha(w.roles),
        .split = switch (j.role) {
            .calibration_fit => .calibration_fit,
            .calibration_val => .calibration_val,
            .dev => .dev,
            .confirm => return error.ConfirmationSealed,
        },
        .position = switch (c.position) {
            .compact => .compact,
            .end => .end,
            .center => .center,
        },
        .middle = plan.middle,
        .d = d,
        .k = k,
        .c = c.c,
        .tail = plan.tail,
        .heads = cfg.num_key_value_heads,
    };
    var t: ?runtime.Capture = null;
    defer if (t) |*cap| cap.deinit();
    var bound: ?Boundary = null;
    defer if (bound) |*b| b.deinit();
    if (need_teacher) {
        t = try runtime.Capture.init(s.device, plan.middle, d, k, 1, cfg.qDim());
        bound = try teacher(a, s, &p, &t.?, w, plan, comp, result);
    }
    var f: ?runtime.Capture = null;
    defer if (f) |*cap| cap.deinit();
    var sidecar: ?fit.Model = null;
    defer if (sidecar) |*sc| sc.deinit();
    if (c.sidecar) |path| {
        result.sidecar_sha256 = try eval.hashFileHex(a, io, path);
        sidecar = try fit.Model.load(a, io, path, meta);
    }
    const start = now();
    if (capture) {
        f = try runtime.Capture.init(s.device, plan.middle, d, k, c.c, cfg.qDim());
        p.capture = &f.?;
        result.trace_staging = (plan.middle * d + plan.groups * 2 * k + cfg.qDim()) * 4;
        if (need_teacher) {
            result.trace_staging += (plan.middle * (d + 2 * k) + cfg.qDim()) * 4;
            result.trace_staging += 2 * (bound.?.conv.logical_bytes + bound.?.res.logical_bytes + bound.?.ssm.logical_bytes);
        }
        if (j.mode == .trace) result.trace_staging += (plan.middle * (d + 3 * k) + plan.groups * 2 * k) * 4;
        if (c.arm == .c) result.trace_staging += plan.middle * 2 * k * 4;
    }
    var first: []const f32 = undefined;
    if (plan.groups == 0) {
        first = try s.prefill(prompt);
    } else {
        if (c.policy != .off) {
            const sel = try ev.select(a, prompt, .{ .start = plan.head, .end = plan.head + plan.middle }, tok, c.policy, c.spans, j.seed);
            result.selection = try a.dupe(ev.Span, sel.spans());
            result.ranking = sel;
            result.selected_tokens = sel.tokens;
            result.dropped = sel.clipped;
            result.selector_ns = now() - start;
        }
        if (c.arm == .oracle_repair) {
            const r = w.required orelse return error.MissingEvidence;
            result.selection = try a.dupe(ev.Span, &.{r});
            result.selected_tokens = r.end - r.start;
        }
        const replay = if (c.arm == .append_replay) result.selected_tokens else 0;
        const extra = if (c.arm == .c or c.arm == .teacher_kv or c.arm == .replacement or c.arm == .oracle_repair) plan.n - plan.deep else if (c.arm == .last_group) c.c - 1 else replay;
        try plan.preflight(cfg.max_position_embeddings, s.max_seq, 512, extra, 0);
        try s.prefillNoLogits(prompt[0..plan.head]);
        if (c.arm == .teacher_kv) try p.install(s, &t.?.k, &t.?.v, plan);
        const repair = (c.arm == .replacement or c.arm == .oracle_repair) and result.selection.len != 0;
        if (repair and !try s.savePrefixCheckpoint()) return error.CheckpointUnavailable;
        if (c.arm == .last_group) try p.replayLast(s, prompt, plan) else try p.middle(s, prompt, plan, &.{});
        if (repair) {
            try s.restorePrefixCheckpoint();
            if (s.pos != plan.head) return error.BadCheckpoint;
            try p.middle(s, prompt, plan, result.selection);
            s.prefix_checkpoints[0].?.valid = false;
        }
        if (c.arm == .append_replay) {
            p.stage = .replay;
            for (result.selection) |r| try s.prefillNoLogits(prompt[r.start..r.end]);
            result.duplicate_mass = result.selected_tokens;
        }
        if (need_teacher) {
            var b = try Boundary.read(s);
            defer b.deinit();
            result.boundary = .{ .post_split = try diff(&t.?.x, &f.?.x), .conv = try diff(&bound.?.conv, &b.conv), .ssm = try diff(&bound.?.ssm, &b.ssm), .residual = try diff(&bound.?.res, &b.res), .attention = try diff(&t.?.attention, &f.?.attention) };
            if (c.arm == .teacher_conv) {
                var cmd = try s.device.beginCommandBuffer();
                defer cmd.deinit();
                const off = 3 * s.gdn_pool.conv_stride_bytes;
                try cmd.encodeBlitCopy(&bound.?.conv, off, &s.gdn_pool.conv_buf.?, off, b.conv.logical_bytes - off);
                _ = try cmd.commitAndWait(null, "phase8_oracle_conv");
            }
        }
        if (sidecar) |*sc| try expansion(a, s, &p, &f.?, plan, sc);
        p.stage = .fine;
        first = try s.prefill(prompt[plan.head + plan.middle ..]);
    }
    result.prefill_ns = now() - start;
    result.physical = s.pos;
    result.kv_capacity = s.main_kv_cap;
    result.post_prefill = score.Sample.get(s.device);
    p.stage = .decode;
    if (free) {
        result.free = try score.greedy(a, s, tok, first, j.greedy_budget, comp, c.arm == .n8);
        result.free_wall_ns = now() - start;
    } else result.score = try score.score(a, s, w, j.n, first, comp, c.arm == .n8);
    result.final = score.Sample.get(s.device);
    result.counts = p.counts;
    const steps = if (free) result.free.?.decode_steps else comp.nll.len - 1;
    if (p.counts.sparse != 0 or p.counts.decode != 64 * steps or s.pos != result.physical + steps) return error.CountMismatch;
    const repair_pass = c.arm == .replacement or c.arm == .oracle_repair or c.arm == .last_group;
    const repaired = if (repair_pass) p.counts.replaced / 64 else 0;
    if (repaired % c.c != 0 or repaired * 64 != p.counts.replaced or result.physical != plan.deep + result.duplicate_mass + repaired - repaired / c.c) return error.BadOwnership;
    for (p.counts.rows, 0..) |rows, li| {
        const rolled_back: usize = if (repaired == 0) 0 else if (c.arm == .last_group) (if (li < 3) c.c else 1) else if (li < 3) plan.middle else plan.groups;
        const final_rows = if (li < 3) plan.n + result.duplicate_mass else result.physical;
        if (rows != final_rows + rolled_back) return error.RowMismatch;
    }
    if (j.trace) |path| {
        var pair = try trace.Pair.init(a, meta);
        defer pair.deinit();
        @memcpy(pair.x, (try f.?.x.asSliceConst(f32))[0..pair.x.len]);
        @memcpy(pair.tk, (try t.?.k.asSliceConst(f32))[0..pair.tk.len]);
        @memcpy(pair.tv, (try t.?.v.asSliceConst(f32))[0..pair.tv.len]);
        @memcpy(pair.fk, (try f.?.k.asSliceConst(f32))[0..pair.fk.len]);
        @memcpy(pair.fv, (try f.?.v.asSliceConst(f32))[0..pair.fv.len]);
        result.trace_sha256 = try pair.save(io, path);
        const tmp = try a.alloc(f32, pair.tk.len);
        for (0..plan.middle) |i| @memcpy(tmp[i * k ..][0..k], pair.fk[i / c.c * k ..][0..k]);
        result.raw_k_current = try ErrorMetric.measure(pair.tk, tmp);
        for (0..plan.middle) |i| @memcpy(tmp[i * k ..][0..k], pair.fv[i / c.c * k ..][0..k]);
        result.raw_v_current = try ErrorMetric.measure(pair.tv, tmp);
    }
}

const Output = struct {
    file: std.Io.File,
    chain: lock.Chain = .{},
    io: std.Io,
    a: A,
    binary: [64]u8,
    job: [64]u8,
    fn emit(out: *Output, id: []const u8, value: anytype) !void {
        const line = try out.chain.row(out.a, .{ .id = id, .binary = &out.binary, .job_sha256 = &out.job, .value = value });
        try out.file.writeStreamingAll(out.io, line);
        try out.file.sync(out.io);
        std.debug.print("P8 {s} {s}\n", .{ id, out.chain.head });
    }
};

fn native(out: *Output, j: Job, w: data.Window, tok: *const model.BpeTokenizer) !void {
    const a = out.a;
    const io = out.io;
    var d = try metal.Device.initDefault();
    defer d.deinit();
    const before = score.Sample.get(&d);
    var ph = try metal.PhotonKernelLib.init(&d);
    defer ph.deinit();
    var g = try q.Qwen38KernelLib.init(&d);
    defer g.deinit();
    var ik = try metal.int8_kernels.Int8KernelLib.init(&d);
    defer ik.deinit();
    var kernel = try q.phase8_pool.Kernel.init(&d);
    defer kernel.deinit();
    const t0 = now();
    var loaded = try q.loadQ38pToMetal(a, io, &d, native_path, .{ .verify_checksum = false, .load_hybrid_coarse = true, .load_mtp = false, .load_vision = false, .load_drafter = false });
    defer loaded.deinit();
    const load_ns = now() - t0;
    const cfg = &loaded.weights.config;
    const cap = j.n + 512 + 64;
    if (cfg.num_hidden_layers != 64 or cfg.max_position_embeddings < cap or loaded.weights.w8a8_prefill == null or cfg.head_dim != 256) return error.UnsupportedBackbone;
    for (cfg.layer_types, 0..) |ty, i| {
        if ((ty == .full_attention) != (i % 4 == 3)) return error.UnsupportedLayerOrder;
        const bank = &loaded.weights.w8a8_prefill.?.banks[i];
        if (!(switch (bank.*) {
            .linear_attention => |*b| b.in_proj_bank.is_per_channel and b.mlp_gate_up_bank.is_per_channel,
            .full_attention => |*b| b.qkv_bank.is_per_channel and b.mlp_gate_up_bank.is_per_channel,
        })) return error.PrecisionMismatch;
    }
    const header = .{ .model = native_hash, .layers = cfg.num_hidden_layers, .order = "GGGA x16", .width = cfg.hidden_size, .ffn = cfg.intermediate_size, .vocab = cfg.vocab_size, .q_heads = cfg.num_attention_heads, .kv_heads = cfg.num_key_value_heads, .hd = cfg.head_dim, .rope_dim = cfg.rotaryDim(), .theta = cfg.rope_theta, .yarn_factor = cfg.rope_yarn_factor, .limit = cfg.max_position_embeddings, .gdn_k = cfg.linear_num_key_heads, .gdn_v = cfg.linear_num_value_heads, .per_channel = true };
    var comp = try score.Comparison.init(a, cfg.vocab_size, j.limit orelse 512);
    for (j.cells) |c| {
        const pool = metal.c_abi.refract_metal_autorelease_pool_push();
        defer metal.c_abi.refract_metal_autorelease_pool_pop(pool);
        const plan = try Plan.init(j.n, c.c, c.tail);
        var r: Result = .{};
        const t = now();
        if (c.arm == .nv) {
            var s = try q.Qwen38MetalSession.init(a, &d, &ph, &g, &ik, &loaded.weights, .{ .max_seq = cap, .max_prefill_chunk = 1024, .kv_precision = .i8, .use_wy_prefill = true, .max_verify_tokens = 1 });
            defer s.deinit();
            r.init = score.Sample.get(&d);
            const start = now();
            const first = try s.prefill(w.ids[0..j.n]);
            r.prefill_ns = now() - start;
            r.physical = s.pos;
            r.post_prefill = score.Sample.get(&d);
            r.score = try score.score(a, &s, w, j.n, first, &comp, false);
            r.final = score.Sample.get(&d);
        } else {
            var h = loaded.hcfg;
            h.recall_mode = .exact;
            h.recall_top_k = 64;
            h.exact_dense_max_tokens = cap;
            h.fine_kv_format = if (c.arm == .nf) .f32 else .i8;
            var s = try Session.initDirectWithPrefillChunk(a, &d, &ph, &g, &ik, &loaded.weights, &loaded.coarse_weights.?, h, cap, 1, c.chunk);
            defer s.deinit();
            if (s.max_batch_chunk != c.chunk or s.max_verify_tokens != 1) return error.InvalidSession;
            r.init = score.Sample.get(&d);
            try predict(a, io, &s, &kernel, j, c, w, tok, &comp, out.binary, &r, false);
        }
        d.drainDeferredReleases();
        if (j.greedy_budget > 0) {
            var h = loaded.hcfg;
            h.recall_mode = .exact;
            h.recall_top_k = 64;
            h.exact_dense_max_tokens = cap;
            h.fine_kv_format = if (c.arm == .nf) .f32 else .i8;
            var fresh = try Session.initDirectWithPrefillChunk(a, &d, &ph, &g, &ik, &loaded.weights, &loaded.coarse_weights.?, h, cap, 1, c.chunk);
            defer fresh.deinit();
            var free_result: Result = .{};
            try predict(a, io, &fresh, &kernel, j, c, w, tok, &comp, out.binary, &free_result, true);
            if (r.physical != free_result.physical or !std.meta.eql(r.counts.?.rows, free_result.counts.?.rows)) return error.InconsistentReplay;
            r.free = free_result.free;
            r.free_counts = free_result.counts;
            r.free_prefill_ns = free_result.prefill_ns;
            r.free_wall_ns = free_result.free_wall_ns;
            if (c.arm == .a1 and r.free.?.first_top1_change != null) return error.A1Diverged;
        }
        d.drainDeferredReleases();
        r.drained = score.Sample.get(&d);
        try out.emit(c.id, .{ .config = c, .partition = j.role, .source = j.source, .source_sha256 = &w.source, .offset = w.offset, .group = &w.group, .seed = j.seed, .tokenizer = data.tokenizer_sha, .plan = plan, .prompt = sha(std.mem.sliceAsBytes(w.ids[0..j.n])), .targets = sha(std.mem.sliceAsBytes(w.ids[j.n..][0..comp.nll.len])), .mask = sha(w.roles[0 .. j.n + comp.nll.len]), .session_capacity = cap, .reservation = 512, .padding = 64, .max_verify_tokens = 1, .batch = 1, .drafter = false, .mtp = false, .speculation = false, .kv = if (c.arm == .nf) @as([]const u8, "fp32") else "int8", .header = header, .before_map = before, .load_ns = load_ns, .session_wall_ns = now() - t, .result = r });
        if (c.arm == .a1 and comp.valid and (r.score.first_nll_change != null or r.score.first_top1_change != null or !std.mem.eql(u8, &r.score.first_logits_sha256, &sha(std.mem.sliceAsBytes(comp.first_logits))))) return error.A1Diverged;
    }
}
pub fn execute(a: A, io: std.Io, args: []const [:0]const u8, out: *std.Io.Writer) !void {
    if (args.len != 5 or !std.mem.eql(u8, args[3], "--p8-job")) return error.ExpectedOneJob;
    const mode = std.meta.stringToEnum(contract.Mode, args[2]) orelse return error.UnknownMode;
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, args[4], a, .limited(1024 * 1024));
    const j = try std.json.parseFromSliceLeaky(Job, a, raw, .{});
    try j.check(mode);
    const binary = try eval.hashFileHex(a, io, try std.process.executablePathAlloc(io, a));
    const job = sha(raw);
    const p7_job = j.cells.len > 0 and j.cells[0].arm == .p7;
    const plans = try a.alloc(Plan, if (p7_job) 0 else j.cells.len);
    for (plans, 0..) |*plan, i| plan.* = try Plan.init(j.n, j.cells[i].c, j.cells[i].tail);
    const resolved = try std.json.Stringify.valueAlloc(a, .{
        .job = j,
        .binary = &binary,
        .job_sha256 = &job,
        .plans = plans,
        .no_drafting = true,
        .depth = 3,
        .head = 256,
        .batch = 1,
        .reservation = 512,
        .padding = 64,
        .max_verify_tokens = 1,
        .comparator = if (p7_job) @as([]const u8, "p7") else "n8",
        .dense_top_k = 64,
        .pruning = false,
        .early_kv = "none",
        .prefix = "cold",
        .native = native_path,
        .native_sha256 = native_hash,
        .p7 = p7_path,
        .p7_sha256 = p7_hash,
        .tokenizer = data.tokenizer_sha,
        .native_bytes = 30196453664,
        .dense_i8_payload_bytes = (j.n + 576) * 16 * 2 * 4 * (256 + 4),
        .dense_f32_payload_bytes = (j.n + 576) * 16 * 2 * 4 * 256 * 4,
        .trace_tf_arrays_upper_bytes = j.n * (5120 + 2 * 1024) * 4 * 2,
        .workspace_included = false,
    }, .{});
    try out.print("{s}\n", .{resolved});
    try out.flush();
    if (mode == .validate or j.mode == .validate) return;
    if (mode == .verify) {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, j.output, a, .limited(256 * 1024 * 1024));
        try lock.verify(a, bytes, j.rows, j.head.?, j.digest.?);
        std.debug.print("P8 verified {d} rows\n", .{j.rows});
        return;
    }
    var ledger = Output{ .a = a, .io = io, .file = try std.Io.Dir.cwd().createFile(io, j.output, .{ .exclusive = true }), .job = job, .binary = binary };
    defer ledger.file.close(io);
    if (mode == .fit) {
        const report = try fit.fitAndEvaluate(a, io, j.fit_inputs, j.validation.?, j.options, j.sidecar.?);
        try ledger.emit("fit", report);
    } else {
        const p7 = j.cells[0].arm == .p7;
        for (j.cells) |c| if ((c.arm == .p7) != p7) return error.MixedModels;
        const path = if (p7) @as([]const u8, p7_path) else native_path;
        if (!std.mem.eql(u8, &try eval.hashFileHex(a, io, path), if (p7) p7_hash else native_hash)) return error.ModelMismatch;
        var tok = try data.tokenizer(a, io);
        defer tok.deinit();
        const w = try data.make(a, io, &tok, j.source, j.n, j.seed, j.debug_id);
        if (p7) {
            const targets = w.ids[j.n..][0 .. j.limit orelse 512];
            var first: ?retention.Result = null;
            for (j.cells) |c| {
                var config = c.retention;
                config.required = w.required;
                var r = try retention.run(a, io, path, w.ids[0..j.n], targets, &tok, config);
                if (first) |*ref| r.compare(ref) else first = r;
                try ledger.emit(c.id, .{ .config = c, .partition = j.role, .source = j.source, .source_sha256 = &w.source, .offset = w.offset, .answer_len = w.answer_len, .model = p7_hash, .group = &w.group, .seed = j.seed, .tokenizer = data.tokenizer_sha, .prompt = sha(std.mem.sliceAsBytes(w.ids[0..j.n])), .targets = sha(std.mem.sliceAsBytes(targets)), .mask = sha(w.roles[0 .. j.n + targets.len]), .reservation = 512, .padding = 64, .batch = 1, .drafter = false, .mtp = false, .speculation = false, .max_verify_tokens = 1, .result = r });
            }
        } else try native(&ledger, j, w, &tok);
    }
    std.debug.print("P8 ledger_sha256={s} head={s} rows={d}\n", .{ try eval.hashFileHex(a, io, j.output), ledger.chain.head, ledger.chain.index });
}
