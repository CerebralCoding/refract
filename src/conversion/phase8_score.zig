const std = @import("std");
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const eval = @import("phase3_eval.zig");
const Window = @import("phase8_data.zig").Window;
pub const now = metal.c_abi.refract_metal_host_time_ns;
pub const Sample = struct {
    physical: u64,
    lifetime_peak: ?u64,
    driver: u64,
    live: usize,
    tracked: u64,
    thermal: metal.memory_telemetry.ThermalState,
    low_power: bool,
    pub fn get(d: *metal.Device) Sample {
        const m = metal.memory_telemetry.OsMemorySample.capture();
        return .{ .physical = m.proc_phys_footprint_bytes, .lifetime_peak = m.proc_os_lifetime_peak_bytes, .driver = d.driverCurrentAllocatedBytesRaw(), .live = d.accounting.atomicLiveBufferCount(), .tracked = d.accounting.atomicTotalAllocatedBytes(), .thermal = m.thermal_state, .low_power = m.low_power_mode };
    }
};
pub const Comparison = struct {
    first_logits: []f32,
    greedy: []u32,
    nll: []f64,
    valid: bool = false,
    free_reference: []u32,
    free_budget: usize = 0,
    free_length: usize = 0,

    pub fn init(a: std.mem.Allocator, vocab: usize, n: usize) !Comparison {
        const first = try a.alloc(f32, vocab);
        errdefer a.free(first);
        const forced = try a.alloc(u32, n);
        errdefer a.free(forced);
        const losses = try a.alloc(f64, n);
        errdefer a.free(losses);
        return .{ .first_logits = first, .greedy = forced, .nll = losses, .free_reference = try a.alloc(u32, max_greedy) };
    }
};
pub const Score = struct {
    loss: eval.RoleMaskedWindowScore,
    nll: []f64,
    first_logits_sha256: [64]u8,
    first_kl: ?f64 = null,
    first_top1_change: ?usize = null,
    first_nll_change: ?usize = null,
    top1_agree: usize = 0,
    near_ties: usize = 0,
    correct: usize = 0,
    answer_exact: ?bool = null,
    decode_ns: u64 = 0,
    p50_ns: u64 = 0,
    p95_ns: u64 = 0,
    worst_ns: u64 = 0,
};
fn logZ(values: []const f32, peak: f64) f64 {
    var sum: f64 = 0;
    for (values) |v| sum += @exp(@as(f64, v) - peak);
    return peak + @log(sum);
}

fn top1(logits: []const f32, ties: *usize) !usize {
    if (logits.len == 0) return error.EmptyLogits;
    var best: usize = 0;
    var next: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, j| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > logits[best]) {
            next = logits[best];
            best = j;
        } else if (j != 0) next = @max(next, v);
    }
    if (logits[best] - next <= 1e-4) ties.* += 1;
    return best;
}

const max_greedy = 512;
pub const Greedy = struct {
    budget: usize,
    tokens: usize = 0,
    decisions: usize = 0,
    decode_steps: usize = 0,
    token_sha256: [64]u8,
    stop: enum { eos, im_end, endoftext, budget } = .budget,
    truncated: bool = false,
    first_top1_change: ?usize = null,
    top1_agree: usize = 0,
    compared: usize = 0,
    near_ties: usize = 0,
    max_run: usize = 0,
    repeated_4grams: usize = 0,
    wall_ns: u64 = 0,
    sampling_ns: u64 = 0,
    decode_ns: u64 = 0,
    sampling_step_ns: []const u64 = &.{},
    decode_step_ns: []const u64 = &.{},
    p50_ns: u64 = 0,
    p95_ns: u64 = 0,
    worst_ns: u64 = 0,
};

/// One decision from the final prompt logit, then one synchronized decode per further decision.
/// A sampled stop is compared against Native but never emitted or fed back.
pub fn greedy(a: std.mem.Allocator, s: anytype, tok: *const model.BpeTokenizer, first: []const f32, budget: usize, comp: *Comparison, native: bool) !Greedy {
    if (budget == 0 or budget > max_greedy) return error.InvalidGreedyBudget;
    if (!native and comp.free_length == 0) return error.MissingNativeGreedy;
    if (comp.free_length != 0 and budget != comp.free_budget) return error.GreedyBudgetMismatch;
    var r = Greedy{ .budget = budget, .token_sha256 = undefined };
    var samples: [max_greedy]u64 = undefined;
    var steps: [max_greedy - 1]u64 = undefined;
    var ids: [max_greedy]u32 = undefined;
    var logits = first;
    const start = now();
    const eos = tok.eosId();
    const im_end = tok.lookupTokenId("<|im_end|>");
    const endoftext = tok.lookupTokenId("<|endoftext|>");
    for (0..budget) |i| {
        const sample_start = now();
        if (logits.len != comp.first_logits.len) return error.LogitSizeMismatch;
        const best = try top1(logits, &r.near_ties);
        if (best >= tok.vocabSize()) return error.InvalidToken;
        const id: u32 = @intCast(best);
        ids[i] = id;
        r.decisions += 1;
        if (tok.isSpecialId(id) and id == im_end) {
            r.stop = .im_end;
        } else if (tok.isSpecialId(id) and id == endoftext) {
            r.stop = .endoftext;
        } else if (id == eos) {
            r.stop = .eos;
        }
        samples[i] = now() - sample_start;
        r.sampling_ns += samples[i];
        if (r.stop != .budget) break;
        r.tokens += 1;
        if (r.tokens == budget) break;
        const step_start = now();
        logits = try s.decodeStep(id);
        steps[i] = now() - step_start;
        r.decode_ns += steps[i];
        r.decode_steps += 1;
    }
    r.wall_ns = now() - start;
    r.truncated = r.stop == .budget;
    r.sampling_step_ns = try a.dupe(u64, samples[0..r.decisions]);
    errdefer a.free(r.sampling_step_ns);
    const timings = steps[0..r.decode_steps];
    r.decode_step_ns = try a.dupe(u64, timings);
    if (timings.len > 0) {
        std.mem.sort(u64, timings, {}, std.sort.asc(u64));
        r.p50_ns = timings[timings.len / 2];
        r.p95_ns = timings[timings.len * 95 / 100];
        r.worst_ns = timings[timings.len - 1];
    }
    if (comp.free_length == 0) {
        @memcpy(comp.free_reference[0..r.decisions], ids[0..r.decisions]);
        comp.free_length = r.decisions;
        comp.free_budget = budget;
    } else {
        r.compared = @min(r.decisions, comp.free_length);
        for (0..r.compared) |i| {
            if (ids[i] == comp.free_reference[i]) {
                r.top1_agree += 1;
            } else if (r.first_top1_change == null) r.first_top1_change = i;
        }
    }
    var run: usize = 0;
    var bytes: [max_greedy * 4]u8 = undefined;
    for (ids[0..r.tokens], 0..) |id, i| {
        std.mem.writeInt(u32, bytes[4 * i ..][0..4], id, .little);
        run = if (i > 0 and id == ids[i - 1]) run + 1 else 1;
        r.max_run = @max(r.max_run, run);
        if (i < 4) continue;
        for (0..i - 3) |j| {
            if (std.mem.eql(u32, ids[j..][0..4], ids[i - 3 ..][0..4])) {
                r.repeated_4grams += 1;
                break;
            }
        }
    }
    r.token_sha256 = eval.hashBytesHex(bytes[0 .. 4 * r.tokens]);
    return r;
}

pub fn score(a: std.mem.Allocator, s: anytype, win: Window, n: usize, first: []const f32, comp: *Comparison, native: bool) !Score {
    const targets = win.ids[n..][0..comp.nll.len];
    const l = try a.alloc(u64, targets.len - 1);
    var result: Score = .{ .loss = undefined, .nll = try a.alloc(f64, targets.len), .first_logits_sha256 = eval.hashBytesHex(std.mem.sliceAsBytes(first)) };
    var logits = first;
    var answer = true;
    for (targets, 0..) |token, i| {
        if (token >= logits.len) return error.InvalidToken;
        const best = try top1(logits, &result.near_ties);
        const z = logZ(logits, logits[best]);
        result.nll[i] = z - logits[token];
        if (!std.math.isFinite(result.nll[i])) return error.NonFiniteLogits;
        if (best == token) result.correct += 1 else if (i < win.answer_len) {
            answer = false;
        }
        if (native and !comp.valid) {
            if (i == 0) @memcpy(comp.first_logits, logits);
            comp.greedy[i] = @intCast(best);
            comp.nll[i] = result.nll[i];
        } else if (comp.valid) {
            if (best == comp.greedy[i]) result.top1_agree += 1 else if (result.first_top1_change == null) {
                result.first_top1_change = i;
            }
            if (result.first_nll_change == null and result.nll[i] != comp.nll[i]) result.first_nll_change = i;
            if (i == 0) {
                const tz = logZ(comp.first_logits, comp.first_logits[comp.greedy[0]]);
                var kl: f64 = 0;
                for (comp.first_logits, logits) |t, f| kl += @exp(t - tz) * ((t - tz) - (f - z));
                result.first_kl = kl;
            }
        }
        if (i < l.len) {
            const start = now();
            logits = try s.decodeStep(token);
            l[i] = now() - start;
            result.decode_ns += l[i];
        }
    }
    if (native) comp.valid = true;
    if (win.answer_len != 0 and targets.len >= win.answer_len) result.answer_exact = answer;
    result.loss = try eval.scoreWindowStepNllsWithRoleMask(result.nll, win.roles, n, false);
    std.mem.sort(u64, l, {}, std.sort.asc(u64));
    if (l.len > 0) {
        result.p50_ns = l[l.len / 2];
        result.p95_ns = l[l.len * 95 / 100];
        result.worst_ns = l[l.len - 1];
    }
    return result;
}

test "P8-greedy final-logit first, no feedback on stop or budget, distinct from forced history" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const json =
        \\{"model":{"type":"BPE","vocab":{"a":0,"b":1,"</s>":2}},"eos_token_id":2,
        \\"added_tokens":[{"id":3,"content":"<|endoftext|>","special":true},
        \\{"id":4,"content":"<|im_end|>","special":true},{"id":5,"content":"<|im_start|>","special":true}]}
    ;
    var tok = try model.BpeTokenizer.initFromJsonBytes(a, json);
    defer tok.deinit();
    const Fake = struct {
        calls: usize = 0,
        stop_at: usize = 0,
        pub fn decodeStep(self: *@This(), id: u32) ![]const f32 {
            if (id != 0) return error.UnexpectedToken;
            self.calls += 1;
            return if (self.calls == self.stop_at) &.{ 0, 0, 0, 0, 1, 0 } else &.{ 1, 0, 0, 0, 0, 0 };
        }
    };
    const first = [_]f32{ 1, 1, 0, 0, 0, 0 };
    var s: Fake = .{};
    var comp = try Comparison.init(a, 6, 1);
    comp.valid = true;
    comp.greedy[0] = 1;
    try t.expectError(error.MissingNativeGreedy, greedy(a, &s, &tok, &first, 6, &comp, false));
    try t.expectError(error.InvalidGreedyBudget, greedy(a, &s, &tok, &first, 0, &comp, true));
    try t.expectError(error.InvalidGreedyBudget, greedy(a, &s, &tok, &first, 513, &comp, true));
    try t.expectError(error.NonFiniteLogits, greedy(a, &s, &tok, &.{ 0, 1, 0, 0, std.math.nan(f32), 0 }, 6, &comp, true));
    const ref = try greedy(a, &s, &tok, &first, 6, &comp, true);
    try t.expect(ref.tokens == 6 and ref.decisions == 6 and ref.decode_steps == 5 and s.calls == 5);
    try t.expect(ref.truncated and ref.stop == .budget and ref.near_ties == 1 and ref.max_run == 6 and ref.repeated_4grams == 2);
    try t.expectEqual(eval.hashBytesHex(&@as([24]u8, @splat(0))), ref.token_sha256);
    try t.expect(ref.wall_ns >= ref.sampling_ns + ref.decode_ns and ref.p50_ns <= ref.p95_ns and ref.p95_ns <= ref.worst_ns);
    try t.expect(ref.sampling_step_ns.len == 6 and ref.decode_step_ns.len == 5);
    s = .{ .stop_at = 3 };
    const changed = try greedy(a, &s, &tok, &first, 6, &comp, true);
    try t.expect(!changed.truncated and changed.stop == .im_end and changed.tokens == 3 and changed.decode_steps == 3 and s.calls == 3);
    try t.expect(changed.compared == 4 and changed.top1_agree == 3 and changed.first_top1_change == 3);
    s = .{};
    const repeat = try greedy(a, &s, &tok, &first, 6, &comp, false);
    try t.expect(repeat.first_top1_change == null and repeat.top1_agree == 6 and comp.greedy[0] == 1);
    try t.expectError(error.GreedyBudgetMismatch, greedy(a, &s, &tok, &first, 5, &comp, false));
    s = .{};
    const eos = try greedy(a, &s, &tok, &.{ 0, 0, 1, 0, 0, 0 }, 6, &comp, false);
    const end = try greedy(a, &s, &tok, &.{ 0, 0, 0, 1, 0, 0 }, 6, &comp, false);
    try t.expect(eos.stop == .eos and end.stop == .endoftext and eos.tokens == 0 and end.first_top1_change == 0 and s.calls == 0);
    try t.expectEqual(eval.hashBytesHex(""), eos.token_sha256);
}
