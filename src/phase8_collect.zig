const std = @import("std");
const lock = @import("conversion/phase8_lock.zig");
const contract = @import("conversion/phase8_contract.zig");
const fit = @import("conversion/phase8_calibration.zig");
const trace = @import("conversion/phase8_trace.zig");
const A = std.mem.Allocator;
const Io = std.Io;
const Digest = trace.Digest;
const str = []const u8;
const ledger = "docs/experiments/wsp/phase8_dev_ledger.jsonl";
const local = "zig-out/phase8/collected.jsonl";
const verify_job = "jobs/p8/verify.json";

fn sha(data: str) Digest {
    return std.fmt.bytesToHex(trace.sha(data), .lower);
}
fn eql(a: str, b: str) bool {
    return std.mem.eql(u8, a, b);
}

// Retain the checked source row verbatim, including numeric lexemes and its original chain.
const Raw = struct {
    bytes: str,
    pub fn jsonStringify(x: Raw, w: *std.json.Stringify) !void {
        try w.beginWriteRaw();
        try w.writer.writeAll(x.bytes);
        w.endWriteRaw();
    }
};
const Envelope = struct {
    sha256: Digest,
    payload: struct {
        index: usize,
        previous: Digest,
        result: struct { id: str, binary: Digest, job_sha256: Digest, value: std.json.Value },
    },
};
const Score = struct {
    loss: struct { scored_tokens: usize, full_nll_sum: f64, mean_nll: f64 },
    nll: []const f64,
    decode_ns: u64,
    correct: usize,
    answer_exact: ?bool = null,
    first_top1_change: ?usize = null,
};
const Input = struct {
    config: contract.Cell,
    partition: str,
    source: str,
    seed: u64,
    group: Digest,
    prompt: Digest,
    targets: Digest,
    mask: Digest,
    tokenizer: Digest,
    result: struct {
        prefill_ns: u64,
        score: ?Score = null,
        teacher: ?Score = null,
        mean_nll: ?f64 = null,
        target_count: ?usize = null,
        decode_ns: ?u64 = null,
        correct: ?usize = null,
        evictions: ?u64 = null,
    },
    fn metrics(v: Input, steps: usize) !Metrics {
        const r = v.result;
        if (v.config.arm == .p7) {
            if (r.target_count != steps or r.score != null) return error.TargetMismatch;
            const mean = r.mean_nll orelse return error.MissingScore;
            if (!std.math.isFinite(mean)) return error.BadLoss;
            return .{ .sum = mean * toF(steps), .n = steps, .prefill = r.prefill_ns, .decode = r.decode_ns orelse return error.MissingTime, .correct = r.correct orelse return error.MissingScore };
        }
        const s = r.score orelse return error.MissingScore;
        if (s.nll.len != steps or s.loss.scored_tokens == 0 or s.loss.scored_tokens > steps) return error.TargetMismatch;
        try trace.finite(s.nll);
        if (!std.math.isFinite(s.loss.full_nll_sum) or s.loss.mean_nll != s.loss.full_nll_sum / toF(s.loss.scored_tokens)) return error.BadLoss;
        return .{ .sum = s.loss.full_nll_sum, .n = s.loss.scored_tokens, .prefill = r.prefill_ns, .decode = s.decode_ns, .correct = s.correct };
    }
    fn check(v: Input, a: A, job: contract.Job, cell: contract.Cell) !void {
        if (!eql(v.partition, @tagName(job.role)) or !eql(v.source, @tagName(job.source)) or v.seed != job.seed) return error.WrongJob;
        for ([_]Digest{ v.group, v.prompt, v.targets, v.mask, v.tokenizer }) |hash| try trace.validateHash(hash);
        if (!eql(try std.json.Stringify.valueAlloc(a, v.config, .{}), try std.json.Stringify.valueAlloc(a, cell, .{}))) return error.ConfigMismatch;
    }
    fn sameWindow(v: Input, b: Input) bool {
        return eql(&v.group, &b.group) and eql(&v.prompt, &b.prompt) and eql(&v.targets, &b.targets) and eql(&v.mask, &b.mask) and eql(&v.tokenizer, &b.tokenizer);
    }
};
const Metrics = struct { sum: f64, n: usize, prefill: u64, decode: u64, correct: usize };
fn toF(i: anytype) f64 {
    return @floatFromInt(i);
}
fn rel(delta: f64) f64 {
    return 100 * std.math.expm1(delta);
}

const Observation = struct {
    key: Digest,
    group: Digest,
    window: Digest,
    sum_delta: f64,
    n: usize,
    label: str,
    length: usize,
    steps: usize,
};
const Totals = struct {
    sum: f64 = 0,
    n: usize = 0,
    fn add(t: *Totals, delta: f64, n: usize) void {
        t.sum += delta;
        t.n += n;
    }
    fn pct(t: Totals) f64 {
        return rel(t.sum / toF(t.n));
    }
};
const Interval = struct { low: f64, high: f64 };
fn bootstrap(clusters: []const Totals) ?Interval {
    if (clusters.len < 2) return null;
    var prng = std.Random.Xoshiro256.init(8);
    const rand = prng.random();
    var draws: [10000]f64 = undefined;
    for (&draws) |*d| {
        var t: Totals = .{};
        for (0..clusters.len) |_| {
            const g = clusters[rand.uintLessThan(usize, clusters.len)];
            t.add(g.sum, g.n);
        }
        d.* = t.pct();
    }
    std.mem.sort(f64, &draws, {}, std.sort.asc(f64));
    return .{ .low = draws[249], .high = draws[9749] };
}

fn summarize(a: A, observations: []const Observation) !void {
    std.debug.print("Exploratory paired N8 relative PPL, whole source groups, Xoshiro256 seed 8, 10000 draws. Repeated windows use the first pair.\n", .{});
    var reported = std.AutoHashMap(Digest, void).init(a);
    for (observations) |o| {
        if ((try reported.getOrPut(o.key)).found_existing) continue;
        var seen = std.AutoHashMap(Digest, void).init(a);
        var groups = std.AutoArrayHashMapUnmanaged(Digest, Totals).empty;
        var total: Totals = .{};
        for (observations) |r| {
            if (!eql(&o.key, &r.key) or (try seen.getOrPut(r.window)).found_existing) continue;
            const entry = try groups.getOrPut(a, r.group);
            if (!entry.found_existing) entry.value_ptr.* = .{};
            entry.value_ptr.add(r.sum_delta, r.n);
            total.add(r.sum_delta, r.n);
        }
        std.debug.print("{s} n={d} targets={d} groups={d} windows={d} dPPL={d:.4}%", .{ o.label, o.length, o.steps, groups.count(), seen.count(), total.pct() });
        if (bootstrap(groups.values())) |ci| std.debug.print(" CI95=[{d:.4},{d:.4}]%", .{ ci.low, ci.high });
        if (groups.count() < 8) std.debug.print(" UNDERPOWERED", .{});
        std.debug.print("\n", .{});
    }
}

const Collector = struct {
    a: A,
    chain: lock.Chain = .{},
    bytes: std.ArrayList(u8) = .empty,
    names: std.StringHashMapUnmanaged(void) = .empty,
    jobs: std.AutoHashMapUnmanaged(Digest, void) = .empty,
    files: std.StringHashMapUnmanaged(void) = .empty,
    paired: std.ArrayList(Observation) = .empty,
    incomplete: usize = 0,
    observed: usize = 0,
    expected: usize = 0,

    fn emit(c: *Collector, payload: anytype) !void {
        const line = try c.chain.row(c.a, payload);
        try c.bytes.appendSlice(c.a, line);
    }

    fn collect(c: *Collector, path: str, job: contract.Job, job_hash: Digest, raw: str, partial: bool) !void {
        const a = c.a;
        const name = std.fs.path.basename(path);
        if ((try c.names.getOrPut(a, name)).found_existing or (try c.jobs.getOrPut(a, job_hash)).found_existing or (try c.files.getOrPut(a, job.output)).found_existing) return error.DuplicateJob;
        const expected = if (job.mode == .fit) @as(usize, 1) else job.cells.len;
        const prefix = if (std.mem.lastIndexOfScalar(u8, raw, '\n')) |end| raw[0 .. end + 1] else raw[0..0];
        const rows = std.mem.countScalar(u8, prefix, '\n');
        if (rows > expected or (rows == expected and raw.len != prefix.len)) return error.ExtraResult;
        const complete = rows == expected;
        if (!complete and !partial) return error.Incomplete;
        var source_head: ?Digest = null;
        if (rows != 0) {
            const last = std.mem.lastIndexOfScalar(u8, prefix[0 .. prefix.len - 1], '\n');
            const final = try std.json.parseFromSliceLeaky(Envelope, a, prefix[if (last) |i| i + 1 else 0 .. prefix.len - 1], .{});
            source_head = final.sha256;
            try lock.verify(a, prefix, rows, &source_head.?, &sha(prefix));
        }
        const provenance = .{
            .job = path,
            .job_sha256 = job_hash,
            .output = job.output,
            .output_sha256 = sha(raw),
            .output_head = source_head,
            .expected = expected,
            .observed = rows,
            .complete = complete,
            .trailing_bytes = raw.len - prefix.len,
        };
        var first: ?Input = null;
        var base: ?Metrics = null;
        var binary: ?Digest = null;
        var lines = std.mem.tokenizeScalar(u8, prefix, '\n');
        var i: usize = 0;
        while (lines.next()) |line| : (i += 1) {
            const row = try std.json.parseFromSliceLeaky(Envelope, a, line, .{});
            const r = row.payload.result;
            try trace.validateHash(r.binary);
            if (binary) |b| if (!eql(&b, &r.binary)) return error.MixedBinaries;
            binary = r.binary;
            const expected_id = if (job.mode == .fit) "fit" else job.cells[i].id;
            if (!eql(r.id, expected_id) or !eql(&r.job_sha256, &job_hash)) return error.WrongJob;
            const id = try std.fmt.allocPrint(a, "{s}/{s}", .{ name, r.id });
            if (job.mode == .fit) {
                const report = try std.json.parseFromValueLeaky(fit.Report, a, r.value, .{});
                if (!std.meta.eql(job.options, report.options) or report.stats.groups != job.fit_inputs.len) return error.WrongFit;
                std.debug.print("{s} rows={d}/{d} K error={d:.6}/{d:.6} V error={d:.6}/{d:.6} bytes={d} rcond={e}\n", .{ id, report.train.samples, report.validation.samples, report.train.k.relative, report.validation.k.relative, report.train.v.relative, report.validation.v.relative, report.stats.parameter_bytes, report.stats.reciprocal_condition });
            } else {
                const input = try std.json.parseFromValueLeaky(Input, a, r.value, .{ .ignore_unknown_fields = true });
                try input.check(a, job, job.cells[i]);
                const steps = job.limit orelse 512;
                const m = try input.metrics(steps);
                if (first) |f| {
                    if (!input.sameWindow(f) or m.n != base.?.n) return error.WindowMismatch;
                } else {
                    first = input;
                    base = m;
                }
                const mean = m.sum / toF(m.n);
                std.debug.print("{s} n={d} score={d} NLL={d:.6} PPL={d:.6} correct={d} prefill={d:.4}s", .{ id, job.n, m.n, mean, @exp(mean), m.correct, toF(m.prefill) * 1e-9 });
                if (m.decode > 0 and steps > 1) std.debug.print(" forced={d:.3}tok/s", .{toF(steps - 1) * 1e9 / toF(m.decode)});
                if (!input.config.oracle()) std.debug.print(" prefill+steps={d:.5}s", .{(toF(m.prefill) + toF(m.decode)) * 1e-9});
                if (input.result.evictions) |evictions| std.debug.print(" evictions={d}", .{evictions});
                if (input.result.score) |s| {
                    if (s.answer_exact) |ok| std.debug.print(" answer={}", .{ok});
                    if (s.first_top1_change) |at| std.debug.print(" top1_change={d}", .{at});
                }
                if (input.result.teacher) |t| std.debug.print(" dPPL_T={d:.4}%", .{rel(m.sum / toF(m.n) - t.loss.mean_nll)});
                if (i > 0 and first.?.config.arm == .n8) {
                    const b = base.?;
                    std.debug.print(" dPPL_N8={d:.4}%", .{rel((m.sum - b.sum) / toF(m.n))});
                    if (m.prefill > 0 and m.decode > 0) std.debug.print(" prefill_ratio={d:.3} decode_ratio={d:.3}", .{ toF(b.prefill) / toF(m.prefill), toF(b.decode) / toF(m.decode) });
                    if (steps > 1 and !input.config.oracle()) {
                        const saving = toF(b.prefill) - toF(m.prefill);
                        const cost = (toF(m.decode) - toF(b.decode)) / toF(steps - 1);
                        if (saving * cost > 0) {
                            std.debug.print(" linear_crossing_steps={d:.1}", .{saving / cost});
                        } else {
                            std.debug.print(" no_positive_crossing", .{});
                        }
                    }
                    if (complete and job.role == .dev and job.source != .p6_debug and !input.config.oracle()) {
                        var candidate = input.config;
                        var comparator = first.?.config;
                        candidate.id = "";
                        comparator.id = "";
                        const key = sha(try std.json.Stringify.valueAlloc(a, .{ candidate, comparator, r.binary, job.n, steps }, .{}));
                        const window = sha(try std.json.Stringify.valueAlloc(a, .{ input.prompt, input.targets, input.mask }, .{}));
                        try c.paired.append(a, .{ .key = key, .window = window, .group = input.group, .sum_delta = m.sum - b.sum, .n = m.n, .label = id, .length = job.n, .steps = steps });
                    }
                }
                std.debug.print("\n", .{});
            }
            try c.emit(.{ .id = id, .status = if (complete) @as(str, "COMPLETE") else "PARTIAL", .source = provenance, .row = Raw{ .bytes = line } });
        }
        if (i != rows) return error.Incomplete;
        if (!complete) {
            const missing = try a.alloc(str, expected - rows);
            for (missing, rows..) |*cell, j| cell.* = if (job.mode == .fit) "fit" else job.cells[j].id;
            const id = try std.fmt.allocPrint(a, "{s}/#INCOMPLETE", .{name});
            try c.emit(.{ .id = id, .status = "INCOMPLETE", .source = provenance, .missing = missing });
            c.incomplete += 1;
            std.debug.print("{s} INCOMPLETE ({d}/{d} rows)\n", .{ name, rows, expected });
        }
        c.expected += expected;
        c.observed += rows;
    }

    fn verify(c: *Collector) !Digest {
        const digest = sha(c.bytes.items);
        try lock.verify(c.a, c.bytes.items, c.chain.index, &c.chain.head, &digest);
        return digest;
    }
};

fn writeExclusive(io: Io, path: str, bytes: str) !void {
    const file = try Io.Dir.cwd().createFile(io, path, .{ .exclusive = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
    try file.sync(io);
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    const partial = args.len > 1 and eql(args[1], "--partial");
    const check = args.len > 1 and eql(args[1], "--check");
    const start: usize = if (partial or check) 2 else 1;
    if (args.len <= start) return error.ExpectedJobs;
    const cwd = Io.Dir.cwd();
    for ([_]str{ ledger, local, verify_job }) |path| {
        if (check) break;
        cwd.access(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        return error.PathAlreadyExists;
    }
    var c: Collector = .{ .a = a };
    for (args[start..]) |path| {
        errdefer std.debug.print("Collection failed for {s}\n", .{path});
        const raw_job = try cwd.readFileAlloc(io, path, a, .limited(1024 * 1024));
        const job = try std.json.parseFromSliceLeaky(contract.Job, a, raw_job, .{});
        if (job.mode != .eval and job.mode != .trace and job.mode != .fit) return error.InvalidMode;
        try job.check(job.mode);
        const raw_output = try cwd.readFileAlloc(io, job.output, a, .limited(256 * 1024 * 1024));
        try c.collect(path, job, sha(raw_job), raw_output, partial);
    }
    if (c.bytes.items.len > 256 * 1024 * 1024) return error.LedgerTooLarge;
    const digest = try c.verify();
    const pins = contract.Job{ .mode = .verify, .output = local, .rows = c.chain.index, .head = &c.chain.head, .digest = &digest };
    try pins.check(.verify);
    const json = try std.json.Stringify.valueAlloc(a, .{ .mode = pins.mode, .output = pins.output, .rows = pins.rows, .head = pins.head, .digest = pins.digest }, .{});
    try summarize(a, c.paired.items);
    if (!check) {
        try writeExclusive(io, ledger, c.bytes.items);
        try writeExclusive(io, local, c.bytes.items);
        try writeExclusive(io, verify_job, try std.mem.concat(a, u8, &.{ json, "\n" }));
    }
    std.debug.print("P8 ledger_sha256={s} head={s} rows={d} results={d}/{d} incomplete_jobs={d}\n", .{ digest, c.chain.head, c.chain.index, c.observed, c.expected, c.incomplete });
}

test "P8-collect full raw envelopes, coverage, chain, identity and partial receipts" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const job = contract.Job{ .mode = .eval, .output = "zig-out/phase8/test.jsonl", .limit = 2, .cells = &.{
        .{ .arm = .n8, .id = "control" }, .{ .arm = .a, .id = "probe", .c = 4, .jump = true, .beta = 0.55 },
    } };
    try job.check(.eval);
    const digest = sha(try std.json.Stringify.valueAlloc(a, job, .{}));
    var chain: lock.Chain = .{};
    var rows: [2]str = undefined;
    for (job.cells, &rows) |cell, *line| {
        const input = Input{ .config = cell, .partition = "dev", .source = "copy", .seed = job.seed, .group = sha("group"), .prompt = sha("prompt"), .targets = sha("targets"), .mask = sha("mask"), .tokenizer = sha("text"), .result = .{ .prefill_ns = 100, .score = .{ .loss = .{ .mean_nll = 1.5, .full_nll_sum = 3, .scored_tokens = 2 }, .nll = &.{ 1.23456789012345, 1.76543210987655 }, .decode_ns = 12345, .correct = 0 } } };
        line.* = try chain.row(a, .{ .id = cell.id, .binary = sha("exe"), .job_sha256 = digest, .value = input });
    }
    const raw = try std.mem.concat(a, u8, &rows);
    var complete = Collector{ .a = a };
    try complete.collect("fixture.json", job, digest, raw, false);
    _ = try complete.verify();
    try t.expectEqual(@as(usize, 2), complete.observed);
    try t.expect(std.mem.indexOf(u8, complete.bytes.items, rows[1][0 .. rows[1].len - 1]) != null);
    try t.expectError(error.DuplicateJob, complete.collect("fixture.json", job, digest, raw, false));
    var strict = Collector{ .a = a };
    try t.expectError(error.Incomplete, strict.collect("fixture.json", job, digest, rows[0], false));
    var wrong = Collector{ .a = a };
    try t.expectError(error.WrongJob, wrong.collect("fixture.json", job, sha("other"), raw, false));
    var partial = Collector{ .a = a };
    try partial.collect("fixture.json", job, digest, raw[0 .. raw.len - 4], true);
    _ = try partial.verify();
    try t.expect(partial.incomplete == 1 and partial.observed == 1 and partial.expected == 2 and partial.paired.items.len == 0);
    try t.expect(std.mem.indexOf(u8, partial.bytes.items, "INCOMPLETE") != null);
    var empty = Collector{ .a = a };
    try empty.collect("fixture.json", job, digest, "", true);
    _ = try empty.verify();
    try t.expect(empty.incomplete == 1 and empty.observed == 0);
    var bad = Collector{ .a = a };
    raw[std.mem.indexOf(u8, raw, "1.2345").?] = '2';
    try t.expectError(error.BadPayload, bad.collect("fixture.json", job, digest, raw, true));
}

test "P8-collect source bootstrap resamples complete weighted clusters" {
    const t = std.testing;
    const groups = [_]Totals{ .{ .sum = 1, .n = 10 }, .{ .sum = -1, .n = 100 } };
    try t.expect(bootstrap(groups[0..1]) == null);
    const ci = bootstrap(&groups).?;
    try t.expectApproxEqAbs(rel(-0.01), ci.low, 1e-10);
    try t.expectApproxEqAbs(rel(0.1), ci.high, 1e-10);
}
