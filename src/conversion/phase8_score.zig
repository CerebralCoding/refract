const std = @import("std");
const metal = @import("../metal/mod.zig");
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

    pub fn init(a: std.mem.Allocator, vocab: usize, n: usize) !Comparison {
        return .{ .first_logits = try a.alloc(f32, vocab), .greedy = try a.alloc(u32, n), .nll = try a.alloc(f64, n) };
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

pub fn score(a: std.mem.Allocator, s: anytype, win: Window, n: usize, first: []const f32, comp: *Comparison, native: bool) !Score {
    const targets = win.ids[n..][0..comp.nll.len];
    const l = try a.alloc(u64, targets.len - 1);
    var result: Score = .{ .loss = undefined, .nll = try a.alloc(f64, targets.len), .first_logits_sha256 = eval.hashBytesHex(std.mem.sliceAsBytes(first)) };
    var logits = first;
    var answer = true;
    for (targets, 0..) |token, i| {
        if (token >= logits.len) return error.InvalidToken;
        var best: usize = 0;
        var next: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, j| {
            if (!std.math.isFinite(v)) return error.NonFiniteLogits;
            if (v > logits[best]) {
                next = logits[best];
                best = j;
            } else if (j != 0) next = @max(next, v);
        }
        if (logits[best] - next <= 1e-4) result.near_ties += 1;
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
