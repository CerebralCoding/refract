const std = @import("std");
const metal = @import("../metal/mod.zig");
const gdn = @import("gdn_metal.zig");
const Plan = @import("phase8_plan.zig");
const Kernel = @import("phase8_pool.zig").Kernel;
const Span = @import("../conversion/phase8_evidence.zig").Span;
const slice = metal.BufferSlice.whole;

pub const Stage = enum { fine, early, pooled, replay, replacement, teacher, decode };
pub const Counts = struct {
    rows: [64]usize = @splat(0),
    fine: usize = 0,
    pooled: usize = 0,
    replayed: usize = 0,
    replaced: usize = 0,
    reconstructed_kv: usize = 0,
    padding: usize = 0,
    decode: usize = 0,
    w8a8: usize = 0,
    hint8: usize = 0,
    other: usize = 0,
    stacked_single_read: usize = 0,
    single_read: usize = 0,
    jumps: usize = 0,
    dense: usize = 0,
    short_f32: usize = 0,
    sparse: usize = 0,
    min_ratio: ?f32 = null,
    max_gain: f32 = 0,
    zero: usize = 0,
    clipped: usize = 0,
    coarse_chunks: usize = 0,
    max_coarse_rows: usize = 0,
    last_coarse_rows: usize = 0,
    pub fn record(self: *Counts, stage: Stage, layer: usize, m: usize, w8: bool, hint: bool) void {
        if (stage != .decode) self.rows[layer] += m;
        switch (stage) {
            .pooled => self.pooled += m,
            .replay => self.replayed += m,
            .replacement => self.replaced += m,
            .decode => self.decode += m,
            else => self.fine += m,
        }
        if (w8) self.w8a8 += m else if (hint) self.hint8 += m else self.other += m;
    }
};

pub const Capture = struct {
    attention: metal.Buffer,
    x: metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    pub fn init(device: *metal.Device, rows: usize, d: usize, kv: usize, c: usize, q: usize) !Capture {
        var x = try device.allocShared(rows * d * 4);
        errdefer x.deinit();
        var k = try device.allocShared(rows / c * kv * 4);
        errdefer k.deinit();
        var attention = try device.allocShared(q * 4);
        errdefer attention.deinit();
        return .{ .attention = attention, .x = x, .k = k, .v = try device.allocShared(rows / c * kv * 4) };
    }
    pub fn deinit(self: *Capture) void {
        self.attention.deinit();
        self.x.deinit();
        self.k.deinit();
        self.v.deinit();
    }
};

pub const Run = struct {
    kernel: *Kernel,
    c: usize,
    pool: Plan.Pool,
    position: Plan.Position,
    jump: bool,
    beta: f32,
    log_mass: bool,
    stage: Stage = .fine,
    counts: Counts = .{},
    logical: usize = 0,
    expanded: usize = 0,
    dest: usize = 0,
    capture: ?*Capture = null,

    pub fn rope(self: *const Run, base: usize, _: usize, layer: usize) gdn.RopeSeries {
        if (self.position == .compact or (self.stage != .pooled and self.expanded > 0 and layer == 3)) return .{ .start = base };
        if (self.stage == .pooled) return .{
            .start = self.logical + (if (self.position == .end) self.c - 1 else (self.c - 1) / 2),
            .half = self.position == .center and self.c % 2 == 0,
            .step = @intCast(self.c),
        };
        return .{ .start = if (self.stage == .fine or self.stage == .decode or self.stage == .replacement) base + self.logical else base };
    }

    fn coarse(self: *Run, s: anytype, ids: []const u32, start: usize, end: usize) !void {
        var at = start;
        while (at < end) {
            const take = @min(s.max_batch_chunk, end - at);
            if (take % self.c != 0) return error.UnalignedChunk;
            const m = take / self.c;
            self.stage = .early;
            self.logical = at;
            self.dest = (at - 256) / self.c;
            try s.prefillNoLogits(ids[at..][0..take]);
            for (self.kernel.stats) |st| {
                if (!std.math.isFinite(st.ratio) or !std.math.isFinite(st.gain)) return error.NonFinitePooling;
                self.counts.min_ratio = @min(self.counts.min_ratio orelse st.ratio, st.ratio);
                self.counts.max_gain = @max(self.counts.max_gain, st.gain);
                self.counts.zero += st.zero;
                self.counts.clipped += st.clipped;
            }
            self.stage = .pooled;
            self.counts.coarse_chunks += 1;
            self.counts.max_coarse_rows = @max(self.counts.max_coarse_rows, m);
            self.counts.last_coarse_rows = m;
            s.fast_kernels.phase8_mass.hi = @intCast(s.pos + m);
            try s.prefillNoLogits(ids[at..][0..m]);
            at += take;
        }
    }

    pub fn middle(self: *Run, s: anytype, ids: []const u32, plan: Plan.Plan, repair: []const Span) !void {
        var at = plan.head;
        const end = at + plan.middle;
        s.fast_kernels.phase8_mass = .{ .lo = @intCast(at), .bias = if (self.log_mass) @log(@as(f32, @floatFromInt(self.c))) else 0 };
        for (repair, 0..) |r, i| {
            const lo = std.mem.alignBackward(usize, r.start, self.c);
            const hi = std.mem.alignForward(usize, r.end, self.c);
            if (lo < at or hi > end or lo >= hi or i >= 4) return error.InvalidRepairRange;
            try self.coarse(s, ids, at, lo);
            self.stage = .replacement;
            self.logical = lo - s.pos;
            s.fast_kernels.phase8_mass.fine_lo[i] = @intCast(s.pos);
            s.fast_kernels.phase8_mass.fine_hi[i] = @intCast(s.pos + hi - lo);
            try s.prefillNoLogits(ids[lo..hi]);
            at = hi;
        }
        try self.coarse(s, ids, at, end);
        self.stage = .fine;
        self.logical = end - s.pos;
    }

    pub fn replayLast(self: *Run, s: anytype, ids: []const u32, plan: Plan.Plan) !void {
        if (plan.groups == 0 or self.capture != null) return error.InvalidRepairRange;
        const end = plan.head + plan.middle;
        const start = end - self.c;
        s.fast_kernels.phase8_mass = .{ .lo = @intCast(plan.head), .bias = if (self.log_mass) @log(@as(f32, @floatFromInt(self.c))) else 0 };
        try self.coarse(s, ids, plan.head, start);
        const pos = s.pos;
        if (!try s.savePrefixCheckpoint()) return error.CheckpointUnavailable;
        defer s.prefix_checkpoints[0].?.valid = false;
        try self.coarse(s, ids, start, end);
        try s.restorePrefixCheckpoint();
        if (s.pos != pos) return error.BadCheckpoint;
        s.fast_kernels.phase8_mass.hi = @intCast(pos);
        self.stage = .replacement;
        self.logical = start - pos;
        try s.prefillNoLogits(ids[start..end]);
        self.stage = .fine;
        self.logical = end - s.pos;
    }

    pub fn install(self: *Run, s: anytype, k: *metal.Buffer, v: *metal.Buffer, plan: Plan.Plan) !void {
        if ((s.pos != plan.head + plan.groups and s.pos != plan.head) or self.expanded != 0) return error.BadExpansion;
        const cfg = &s.weights.config;
        if (k.logical_bytes < plan.middle * cfg.kvDim() * 4 or v.logical_bytes < plan.middle * cfg.kvDim() * 4) return error.InvalidKV;
        try s.ensureMainKvCapacity(s.max_seq, true);
        const st = &s.layer_states[3].full_attention.exact;
        var cmd = try s.device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var enc = try cmd.beginComputeEncoderConcurrent();
            defer enc.end();
            try s.qwen38_kernels.encodeFullKvPrepI8(&enc, slice(k), slice(v), slice(&s.weights.layers[3].full_attention.k_norm), slice(&st.k_fine), slice(&st.v_fine), slice(&st.k_scales.?), slice(&st.v_scales.?), plan.middle, cfg.num_key_value_heads, cfg.head_dim, cfg.rotaryDim(), plan.head, plan.head, st.padded_seq, cfg.rms_norm_eps, cfg.rope_theta, cfg.rope_yarn_factor, cfg.rope_yarn_orig_max_pos, cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow);
        }
        _ = try cmd.commitAndWait(null, "phase8_first_layer_expansion");
        self.expanded = plan.middle - plan.groups;
        self.counts.reconstructed_kv = plan.middle;
    }
};
