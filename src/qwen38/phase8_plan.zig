const std = @import("std");

pub const Pool = enum(u32) { rms, mean, last, energy, low_norm_last };
pub const Position = enum { compact, end, center };
pub const Fallback = enum { none, short_prompt, few_groups, vision, positions, capacity, first_attention };
pub const Contract = enum { stream, final_prompt, offline_oracle };

pub const Slot = struct {
    start: usize,
    end: usize,
    physical: usize,
    rope: f64,
    mass: usize,

    pub fn visible(self: Slot, observed: usize) bool {
        return self.end <= observed;
    }
};

pub const Plan = struct {
    n: usize,
    c: usize,
    head: usize,
    groups: usize,
    middle: usize,
    tail: usize,
    deep: usize,
    fallback: Fallback,

    pub fn init(n: usize, c: usize, min_tail: usize) !Plan {
        if (c != 1 and c != 2 and c != 4 and c != 8) return error.InvalidCompression;
        const head = @min(256, n);
        const groups = (n - head -| min_tail) / c;
        if (c == 1) return exact(n, c, .none);
        if (n < 2048) return exact(n, c, .short_prompt);
        if (groups < 16) return exact(n, c, .few_groups);
        const middle = groups * c;
        const tail = n - head - middle;
        return .{ .n = n, .c = c, .head = head, .groups = groups, .middle = middle, .tail = tail, .deep = head + groups + tail, .fallback = .none };
    }

    pub fn exact(n: usize, c: usize, reason: Fallback) Plan {
        const head = @min(n, 256);
        return .{ .n = n, .c = c, .head = head, .groups = 0, .middle = 0, .tail = n - head, .deep = n, .fallback = reason };
    }

    pub fn slot(self: Plan, physical: usize, position: Position) !Slot {
        if (physical >= self.deep) return error.OutOfBounds;
        const coarse = physical >= self.head and physical < self.head + self.groups;
        const start = physical + @min(self.groups, physical -| self.head) * (self.c - 1);
        const mass = if (coarse) self.c else 1;
        const end = start + mass;
        const rope: f64 = switch (position) {
            .compact => @floatFromInt(physical),
            .end => @floatFromInt(end - 1),
            .center => asFloat(start) + 0.5 * asFloat(mass - 1),
        };
        return .{ .start = start, .end = end, .physical = physical, .rope = rope, .mass = mass };
    }

    pub fn preflight(self: Plan, logical: usize, physical: usize, reserve: usize, replay: usize, temporary: usize) !void {
        if (self.n > logical or reserve > logical - self.n) return error.ContextLengthExceeded;
        var left = physical;
        for ([_]usize{ self.deep, reserve, replay, temporary }) |count| {
            if (count > left) return error.CacheExhausted;
            left -= count;
        }
    }

    pub fn rows(self: Plan, layers: usize, depth: usize) !usize {
        if (depth > layers or (depth == 0 and self.groups > 0)) return error.InvalidSplit;
        return std.math.add(usize, try std.math.mul(usize, depth, self.n), try std.math.mul(usize, layers - depth, self.deep));
    }
};

fn asFloat(x: usize) f64 {
    return @floatFromInt(x);
}

pub const PoolStats = struct { ratio: f64, gain: f64, zero: bool, clipped: bool };

/// One complete group, token-major. The energy rule operates on squared lengths before averaging.
pub fn pool(input: []const f64, out: []f64, eps: f64, mode: Pool) !PoolStats {
    if (out.len == 0 or input.len == 0 or input.len % out.len != 0 or !std.math.isFinite(eps) or eps < 0) return error.InvalidShape;
    const c = input.len / out.len;
    const dim = asFloat(out.len);
    var mean_rms: f64 = 0;
    var mean_sq: f64 = 0;
    @memset(out, 0);
    for (0..c) |r| {
        var sq: f64 = 0;
        for (out, input[r * out.len ..][0..out.len]) |*y, x| {
            if (!std.math.isFinite(x)) return error.NonFinite;
            y.* += x / asFloat(c);
            sq += x * x;
        }
        mean_rms += @sqrt(sq / dim + eps) / asFloat(c);
        mean_sq += sq / asFloat(c);
    }
    var sq: f64 = 0;
    for (out) |x| sq += x * x;
    if (!std.math.isFinite(sq) or !std.math.isFinite(mean_sq) or !std.math.isFinite(mean_rms)) return error.NonFinite;
    const rms = @sqrt(sq / dim + eps);
    const ratio = if (mean_rms > 0) rms / mean_rms else 0;
    const last = mode == .last or (mode == .low_norm_last and (sq == 0 or ratio < 1e-3));
    const gain: f64 = if (last or c == 1) 1 else switch (mode) {
        .rms, .low_norm_last => mean_rms / @max(rms, 1e-6),
        .energy => @sqrt(@max(mean_sq, 1e-12) / @max(sq, 1e-12)),
        .last, .mean => 1,
    };
    if (!std.math.isFinite(gain)) return error.NonFinite;
    for (out, input[input.len - out.len ..]) |*x, z| {
        x.* = if (last) z else x.* * gain;
        if (!std.math.isFinite(x.*)) return error.NonFinite;
    }
    const clipped = c != 1 and !last and switch (mode) {
        .energy => sq < 1e-12,
        .rms, .low_norm_last => rms < 1e-6,
        else => false,
    };
    return .{ .ratio = ratio, .gain = gain, .zero = sq == 0, .clipped = clipped };
}

pub const Vec = [2]f64;
pub const Matrix = [2]Vec;
const zero: Matrix = @splat(@splat(0));
const identity: Matrix = .{ .{ 1, 0 }, .{ 0, 1 } };

pub const Step = struct {
    key: Vec,
    value: Vec,
    rho: f64,
    beta: f64,

    pub fn jump(self: Step, c: usize, correct_write: bool) Step {
        if (c == 1) return self;
        var x = self;
        x.rho = std.math.pow(f64, self.rho, asFloat(c));
        x.beta = -std.math.expm1(asFloat(c) * @log(@max(1 - self.beta, 1e-6)));
        if (correct_write and x.beta > 0) {
            const a = self.rho * (1 - self.beta);
            const w = self.beta * geometric(a, c) / x.beta;
            for (&x.value) |*v| v.* *= w;
        }
        return x;
    }

    pub fn apply(self: Step, state: *Matrix) void {
        for (state) |*row| for (row) |*v| {
            v.* *= self.rho;
        };
        for (0..2) |j| {
            const diff = self.beta * (self.value[j] - self.key[0] * state[0][j] - self.key[1] * state[1][j]);
            for (0..2) |i| state[i][j] += self.key[i] * diff;
        }
    }
};

fn geometric(a: f64, c: usize) f64 {
    if (a == 1) return asFloat(c);
    if (a == 0) return 1;
    return -std.math.expm1(asFloat(c) * @log(a)) / (1 - a);
}

fn product(a: Matrix, b: Matrix) Matrix {
    var dst = zero;
    for (0..2) |i| for (0..2) |j| {
        dst[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
    };
    return dst;
}

/// Independent affine oracle, composing the suffix from the last write backwards.
pub fn oracle(initial: Matrix, steps: []const Step) Matrix {
    var suffix = identity;
    var writes = zero;
    var t = steps.len;
    while (t > 0) {
        t -= 1;
        const x = steps[t];
        var a: Matrix = undefined;
        var b: Matrix = undefined;
        for (0..2) |i| for (0..2) |j| {
            a[i][j] = x.rho * (identity[i][j] - x.beta * x.key[i] * x.key[j]);
            b[i][j] = x.beta * x.key[i] * x.value[j];
        };
        const term = product(suffix, b);
        for (0..2) |i| for (0..2) |j| {
            writes[i][j] += term[i][j];
        };
        suffix = product(suffix, a);
    }
    const seed = product(suffix, initial);
    for (0..2) |i| for (0..2) |j| {
        writes[i][j] += seed[i][j];
    };
    return writes;
}

pub const Entry = struct { slot: Slot, key: Vec, value: f64 };

fn rotate(x: Vec, phase: f64) Vec {
    return .{ x[0] * @cos(phase) - x[1] * @sin(phase), x[1] * @cos(phase) + x[0] * @sin(phase) };
}

pub fn attention(query: Vec, position: f64, entries: []const Entry, observed: usize, mass_bias: bool) !f64 {
    const q = rotate(query, position);
    var mx = -std.math.inf(f64);
    var den: f64 = 0;
    var num: f64 = 0;
    var cursor: usize = 0;
    for (entries, 0..) |e, i| {
        const s = e.slot;
        if (s.start != cursor or s.end <= s.start or s.mass != s.end - s.start or s.physical != i) return error.InvalidOwnership;
        cursor = s.end;
        if (!s.visible(observed)) continue;
        const k = rotate(e.key, s.rope);
        const score = (q[0] * k[0] + q[1] * k[1]) / @sqrt(2.0) + if (mass_bias) @log(asFloat(s.mass)) else 0;
        const next = @max(mx, score);
        num = num * @exp(mx - next) + e.value * @exp(score - next);
        den = den * @exp(mx - next) + @exp(score - next);
        mx = next;
    }
    if (den == 0) return error.EmptyAttention;
    if (!std.math.isFinite(num / den)) return error.NonFinite;
    return num / den;
}

/// Two-dimensional FP64 reference. Only committed rows advance the recurrent and KV cursors.
pub const TinyStream = struct {
    const capacity = 4096;
    const Config = struct { c: usize = 4, min_tail: usize = 512, position: Position = .center, mode: Pool = .rms, adapter: u64 = 0 };
    const State = struct {
        ssm: Matrix = zero,
        conv: Vec = @splat(0),
        logical: usize = 0,
        physical: usize = 0,
        entries: [capacity]Entry = undefined,

        fn step(self: *State, input: []const u32, s: Slot, mode: Pool) !void {
            if (s.start != self.logical or s.physical != self.physical or !s.visible(input.len)) return error.InvalidOwnership;
            var group: [16]f64 = undefined;
            for (input[s.start..s.end], 0..) |token, i| {
                group[2 * i] = asFloat(token % 17) / 8 - 1;
                group[2 * i + 1] = asFloat(token % 23) / 11 - 1;
            }
            var residual: Vec = undefined;
            _ = try pool(group[0 .. 2 * s.mass], &residual, 1e-6, mode);
            const x = residual[0] + 0.25 * self.conv[0];
            const y = residual[1] + 0.25 * self.conv[1];
            self.conv = residual;
            const key = Vec{ @cos(x), @sin(x) };
            const fine = Step{ .key = key, .value = .{ x, y }, .rho = 0.98, .beta = 0.45 };
            fine.jump(s.mass, false).apply(&self.ssm);
            self.entries[s.physical] = .{ .slot = s, .key = key, .value = y + self.ssm[0][1] };
            self.logical = s.end;
            self.physical += 1;
        }

        fn score(self: *const State) !f64 {
            if (self.physical == 0) return error.EmptyPrompt;
            const last = self.entries[self.physical - 1];
            return attention(last.key, last.slot.rope, self.entries[0..self.physical], self.logical, true);
        }
    };

    config: Config = .{},
    history: [capacity]u32 = undefined,
    n: usize = 0,
    state: State = .{},
    finalized: bool = false,
    scratch_rows: usize = 0,

    pub fn restore(self: *TinyStream, saved: *const TinyStream) !void {
        if (!std.meta.eql(self.config, saved.config)) return error.IncompatibleSnapshot;
        const charged = self.scratch_rows;
        self.* = saved.*;
        self.scratch_rows = charged;
    }

    pub fn append(self: *TinyStream, ids: []const u32) !void {
        if (ids.len > capacity - self.n) return error.ContextLengthExceeded;
        const p = try Plan.init(self.n + ids.len, self.config.c, self.config.min_tail);
        @memcpy(self.history[self.n..p.n], ids);
        self.n = p.n;
        if (self.finalized) return self.fineTail(&self.state);
        const limit = if (p.c == 1) p.n else p.head + p.groups;
        while (self.state.physical < limit) {
            try self.state.step(self.history[0..self.n], try p.slot(self.state.physical, self.config.position), self.config.mode);
        }
    }

    fn fineTail(self: *const TinyStream, state: *State) !void {
        while (state.logical < self.n) {
            const i = state.logical;
            const coord = if (self.config.position == .compact) state.physical else i;
            try state.step(self.history[0..self.n], .{ .physical = state.physical, .start = i, .end = i + 1, .mass = 1, .rope = asFloat(coord) }, self.config.mode);
        }
    }

    pub fn score(self: *TinyStream) !f64 {
        var scratch = self.state;
        try self.fineTail(&scratch);
        self.scratch_rows += scratch.physical - self.state.physical;
        return scratch.score();
    }

    pub fn finalize(self: *TinyStream) !void {
        try self.fineTail(&self.state);
        self.finalized = true;
    }
};

test "P8-A complete groups, remainder, ownership, fractional phase and preflight" {
    const t = std.testing;
    try t.expectError(error.InvalidCompression, Plan.init(2049, 0, 512));
    try t.expectEqual(Fallback.short_prompt, (try Plan.init(2047, 4, 512)).fallback);
    try t.expectEqual(Fallback.few_groups, (try Plan.init(2049, 4, 2048)).fallback);
    const p = try Plan.init(2049, 4, 512);
    try t.expectEqual(@as(usize, 320), p.groups);
    try t.expectEqual(@as(usize, 1280), p.middle);
    try t.expectEqual(@as(usize, 513), p.tail);
    try t.expectEqual(@as(usize, 1089), p.deep);
    try t.expectEqual(257.5, (try p.slot(256, .center)).rope);
    try t.expectEqual(259.0, (try p.slot(256, .end)).rope);
    try t.expectEqual(1536.0, (try p.slot(576, .center)).rope);
    try t.expectEqual(576.0, (try p.slot(576, .compact)).rope);
    try t.expectError(error.ContextLengthExceeded, p.preflight(2049, 4096, 1, 0, 0));
    try t.expectError(error.CacheExhausted, p.preflight(4096, p.deep + 832, 512, 320, 1));
    try p.preflight(4096, p.deep + 833, 512, 320, 1);
    const long = try Plan.init(131072, 4, 512);
    try t.expectEqual(@as(usize, 32576), long.groups);
    try t.expectEqual(@as(usize, 33344), long.deep);
    try t.expectEqual(@as(usize, 3 * 131072 + 61 * 33344), try long.rows(64, 3));
    for ([_]usize{ 1, 2, 4, 8 }) |c| {
        for ([_]usize{ 0, 1, 255, 256, 257, 2047, 2048, 2049, 2051, 2052, 2053, 4095, 4096, 4097 }) |n| {
            const plan = try Plan.init(n, c, 512);
            var end: usize = 0;
            for (0..plan.deep) |i| {
                const slot = try plan.slot(i, .center);
                try t.expectEqual(end, slot.start);
                try t.expect(!slot.visible(slot.end - 1) and slot.visible(slot.end));
                end = slot.end;
            }
            try t.expectEqual(n, end);
        }
    }
}

test "P8-A pooling preserves distinct RMS and energy statistics" {
    const t = std.testing;
    var out: Vec = undefined;
    _ = try pool(&.{ 3, 4, 3, 4 }, &out, 1e-6, .rms);
    try t.expectEqual(Vec{ 3, 4 }, out);
    const cancel = try pool(&.{ 1, -2, -1, 2 }, &out, 0, .rms);
    try t.expect(cancel.zero and cancel.clipped);
    try t.expectEqual(Vec{ 0, 0 }, out);
    _ = try pool(&.{ 1, -2, -1, 2 }, &out, 0, .low_norm_last);
    try t.expectEqual(Vec{ -1, 2 }, out);
    _ = try pool(&.{ 0, 0, 0, 0 }, &out, 0, .energy);
    try t.expectEqual(Vec{ 0, 0 }, out);
    _ = try pool(&.{ 1, 0, 19, 0 }, &out, 0, .rms);
    try t.expectApproxEqAbs(10.0, out[0], 1e-12);
    _ = try pool(&.{ 1, 0, 19, 0 }, &out, 0, .energy);
    try t.expectApproxEqAbs(@sqrt(181.0), out[0], 1e-12);
    try t.expectError(error.NonFinite, pool(&.{ std.math.nan(f64), 1 }, &out, 0, .rms));
}

test "P8-A FP64 affine recurrence, identical-key correction, changing-key residual" {
    const t = std.testing;
    const x = Step{ .key = .{ 1, 0 }, .value = .{ 1.5, -2 }, .rho = 0.78, .beta = 0.35 };
    try t.expectEqual(x, x.jump(1, false));
    try t.expectEqual(8.0, geometric(1, 8));
    var steps: [4]Step = @splat(x);
    var jumped = identity;
    x.jump(4, false).apply(&jumped);
    var corrected = identity;
    x.jump(4, true).apply(&corrected);
    const exact = oracle(identity, &steps);
    try t.expect(@abs(exact[0][0] - jumped[0][0]) > 1e-3);
    try t.expectApproxEqAbs(std.math.pow(f64, x.rho, 4), exact[1][1], 1e-14);
    for (0..2) |i| for (0..2) |j| {
        try t.expectApproxEqAbs(exact[i][j], corrected[i][j], 1e-14);
    };
    steps[1].key = .{ 0.6, 0.8 };
    steps[2].key = .{ 0, 1 };
    const changed = oracle(identity, &steps);
    try t.expect(@abs(changed[1][1] - corrected[1][1]) > 1e-3);
    var direct = identity;
    for (steps) |step| step.apply(&direct);
    for (0..2) |i| for (0..2) |j| {
        try t.expectApproxEqAbs(changed[i][j], direct[i][j], 1e-14);
    };
}

test "P8-A one softmax over disjoint supports, masked and unequal RoPE logits" {
    const t = std.testing;
    const q = Vec{ 1, 0 };
    var fine: [5]Entry = undefined;
    for (&fine, 0..) |*e, i| e.* = .{ .slot = .{ .start = i, .end = i + 1, .mass = 1, .physical = i, .rope = 0 }, .key = q, .value = if (i == 0) 0 else 1 };
    var coarse = [2]Entry{ fine[0], fine[1] };
    coarse[1].slot.end = 5;
    coarse[1].slot.mass = 4;
    try t.expectApproxEqAbs(try attention(q, 0, &fine, 5, false), try attention(q, 0, &coarse, 5, true), 1e-12);
    try t.expectEqual(0.5, try attention(q, 0, &coarse, 5, false));
    try t.expectEqual(0.0, try attention(q, 0, &coarse, 4, true));
    coarse[1].slot.rope = 2.5;
    try t.expect(@abs(try attention(q, 0, &coarse, 5, true) - 0.8) > 0.1);
    coarse[1].slot.start = 0;
    try t.expectError(error.InvalidOwnership, attention(q, 0, &coarse, 5, true));
}

test "P8-A FP32 recurrence vs composed FP64 oracle around WY-64 boundaries" {
    var steps: [129]Step = undefined;
    var worst: f64 = 0;
    for ([_]usize{ 5, 37, 89 }) |seed| {
        var state: [2][2]f32 = .{ .{ 1, 0 }, .{ 0, 1 } };
        for (&steps, 0..) |*s, t| {
            const x = asFloat(seed + t * 7) * 0.125;
            s.* = .{ .key = .{ @cos(x), @sin(x) }, .value = .{ @sin(x * 2), @cos(x * 3) }, .rho = 0.99, .beta = 0.25 + 0.125 * @sin(x) };
            const k0: f32 = @floatCast(s.key[0]);
            const k1: f32 = @floatCast(s.key[1]);
            const beta: f32 = @floatCast(s.beta);
            for (0..2) |j| {
                state[0][j] *= @floatCast(s.rho);
                state[1][j] *= @floatCast(s.rho);
                const v: f32 = @floatCast(s.value[j]);
                const delta = beta * (v - (k0 * state[0][j] + k1 * state[1][j]));
                state[0][j] += k0 * delta;
                state[1][j] += k1 * delta;
            }
            if ((t + 1) % 64 <= 1 or (t + 1) % 64 == 63) {
                const reference = oracle(identity, steps[0 .. t + 1]);
                for (0..2) |i| for (0..2) |j| {
                    const expected = reference[i][j];
                    const err = @abs(expected - state[i][j]);
                    worst = @max(worst, err);
                    if (err > 1e-5 + 1e-4 * @abs(expected)) {
                        std.debug.print("P8 seed={d} step={d} i={d} j={d} err={e}\n", .{ seed, t + 1, i, j, err });
                        return error.Divergence;
                    }
                };
            }
        }
    }
    std.debug.print("P8 FP32 recurrence worst_abs={e}\n", .{worst});
}

test "P8-A stream pending scratch, four-turn append, adversarial suffix, restore, rollback and frozen continuation" {
    const t = std.testing;
    var ids: [2060]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 47 + 3) % 491);
    for ([_]usize{ 2047, 2048, 2049, 2051, 2052, 2053 }) |n| {
        var one: TinyStream = .{};
        try one.append(ids[0..n]);
        const score = try one.score();
        const plan = try Plan.init(n, 4, 512);
        try t.expectEqual(plan.tail, one.scratch_rows);
        try t.expectEqual(plan.head + plan.groups, one.state.physical);
        for ([_]usize{ 1, 7, 16, 63, 64, 255, 512, 1024 }) |split| {
            var multi: TinyStream = .{};
            while (multi.n < n) try multi.append(ids[multi.n..@min(n, multi.n + split)]);
            try t.expectEqual(score, try multi.score());
            try t.expectEqual(one.state.ssm, multi.state.ssm);
            try t.expectEqual(one.state.conv, multi.state.conv);
        }
        var turns: TinyStream = .{};
        for ([_]usize{ 257, 1023, 2046, n }) |end| {
            try turns.append(ids[turns.n..end]);
            _ = try turns.score();
        }
        try t.expectEqual(score, try turns.score());
        try turns.append(&.{ 100, 101, 102, 103 });
        const altered = try turns.score();
        try turns.restore(&one);
        try t.expectEqual(score, try turns.score());
        try turns.append(&.{ 7, 8, 9, 10 });
        try t.expect(altered != try turns.score());
        try turns.restore(&one);
        try turns.finalize();
        try t.expectEqual(score, try turns.score());
        try t.expectEqual(plan.deep, turns.state.physical);
        const checkpoint = turns;
        try turns.append(&.{ 1, 2, 3, 4, 5 });
        try t.expectEqual(plan.deep + 5, turns.state.physical);
        const greedy = try turns.score();
        try turns.restore(&checkpoint);
        for (1..6) |id| try turns.append(&.{@intCast(id)});
        try t.expectEqual(greedy, try turns.score());
        turns.config.adapter = 42;
        try t.expectError(error.IncompatibleSnapshot, turns.restore(&checkpoint));
    }
}
