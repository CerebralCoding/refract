const std = @import("std");
const data = @import("phase8_data.zig");
const evidence = @import("phase8_evidence.zig");
const plan = @import("../qwen38/phase8_plan.zig");
const retention = @import("phase8_retention.zig");
const fit = @import("phase8_calibration.zig");
pub const Mode = enum { validate, eval, trace, fit, verify };
pub const Arm = enum { n8, nf, nv, p7, a1, a, last_group, append_replay, replacement, c, teacher_kv, teacher_conv, oracle_repair };
pub const Cell = struct {
    id: []const u8,
    arm: Arm,
    chunk: usize = 1024,
    c: usize = 1,
    pool: plan.Pool = .rms,
    position: plan.Position = .compact,
    jump: bool = false,
    beta: f32 = 1,
    mass: bool = false,
    tail: usize = 512,
    policy: evidence.Policy = .off,
    spans: usize = 0,
    retention: retention.Config = .{},
    sidecar: ?[]const u8 = null,
    contract: enum { final_prompt, offline_oracle } = .final_prompt,
    pub fn oracle(self: Cell) bool {
        return self.arm == .teacher_kv or self.arm == .teacher_conv or self.arm == .oracle_repair or self.retention.intervention != .none;
    }
    pub fn check(self: Cell, role: data.Role) !void {
        const c = self.c;
        if (self.id.len == 0 or self.id.len > 80 or (self.chunk != 256 and self.chunk != 512 and self.chunk != 1024 and self.chunk != 2048)) return error.BadCell;
        if (c != 1 and c != 2 and c != 4 and c != 8) return error.BadRatio;
        if (self.tail != 512 and self.tail != 2048) return error.BadTail;
        if (self.oracle() != (self.contract == .offline_oracle) or (self.oracle() and role != .dev)) return error.OracleForbidden;
        if (self.arm != .p7 and !std.meta.eql(self.retention, retention.Config{})) return error.RetentionNeedsP7;
        if (self.retention.required != null or self.retention.padding != 64) return error.BadRetention;
        try self.retention.validate(0);
        if ((self.arm == .replacement or self.arm == .oracle_repair) and self.position == .compact) return error.InvalidRepairPosition;
        if ((self.arm == .p7 or self.arm == .nv) and self.chunk != 1024) return error.FixedChunk;
        const dense = switch (self.arm) {
            .n8, .nf, .nv, .p7, .a1 => true,
            else => false,
        };
        if (dense != (c == 1)) return error.BadRatio;
        if (dense and (self.jump or self.mass or self.position != .compact or self.pool != .rms or self.tail != 512)) return error.InvalidControl;
        if (self.beta != 1 and (!self.jump or (self.beta != 0.55 and self.beta != 0.75))) return error.BadExponent;
        if ((self.arm == .c) != (self.sidecar != null)) return error.InvalidSidecar;
        if (self.sidecar) |p| try local(p);
        if (self.arm == .append_replay or self.arm == .replacement) {
            if ((self.spans != 1 and self.spans != 4) or self.policy == .off) return error.BadSelector;
            if (self.arm == .append_replay and self.position != .compact) return error.InvalidReplayPosition;
        } else if (self.policy != .off or self.spans != 0) return error.BadSelector;
    }
};
pub fn local(path: []const u8) !void {
    const prefix = "zig-out/phase8/";
    if (!std.mem.startsWith(u8, path, prefix) or path.len <= prefix.len or std.mem.indexOf(u8, path, "..") != null or std.mem.indexOfScalar(u8, path[prefix.len..], '/') != null) return error.InvalidOutputPath;
}
pub const Job = struct {
    mode: Mode,
    role: data.Role = .dev,
    source: data.Source = .copy,
    debug_id: ?[]const u8 = null,
    n: usize = 4096,
    seed: u64 = 8,
    limit: ?usize = null,
    greedy_budget: usize = 0,
    cells: []const Cell = &.{},
    output: []const u8,
    trace: ?[]const u8 = null,
    fit_inputs: []const []const u8 = &.{},
    validation: ?[]const u8 = null,
    options: fit.Options = .{},
    sidecar: ?[]const u8 = null,
    rows: usize = 0,
    head: ?[]const u8 = null,
    digest: ?[]const u8 = null,
    pub fn check(self: Job, mode: Mode) !void {
        if (self.role == .confirm) return error.ConfirmationSealed;
        if (mode != .validate and mode != self.mode) return error.WrongMode;
        try local(self.output);
        if (self.greedy_budget > 512 or (self.greedy_budget > 0 and (self.mode != .eval or self.role != .dev or self.cells.len == 0 or self.cells[0].arm != .n8))) return error.BadGreedyBudget;
        if (self.mode != .verify and (self.rows != 0 or self.head != null or self.digest != null)) return error.InvalidReceipt;
        if (self.mode != .fit and !std.meta.eql(self.options, fit.Options{})) return error.InvalidOptions;
        if (self.mode == .verify) {
            if (self.fit_inputs.len != 0 or self.validation != null or self.sidecar != null or self.trace != null or self.limit != null or self.debug_id != null or self.role != .dev) return error.InvalidReceipt;
            if (self.digest == null or self.head == null or self.rows == 0 or self.cells.len != 0) return error.Incomplete;
            if (self.head.?.len != 64 or self.digest.?.len != 64) return error.InvalidReceipt;
            return;
        }
        if (self.n == 0 or self.n > 131072 or (self.limit orelse 512) > 512) return error.BadLength;
        if (self.limit != null and (self.role != .dev or self.limit.? == 0)) return error.DevOnly;
        if (self.mode == .fit) {
            if (self.debug_id != null or self.limit != null or self.options.rank > 128) return error.InvalidFit;
            if (self.options.kind == .ridge and (std.mem.indexOfScalar(usize, &fit.ranks, self.options.rank) == null or std.mem.indexOfScalar(f64, &fit.etas, self.options.eta) == null)) return error.InvalidOptions;
            if (self.role != .calibration_fit or self.fit_inputs.len == 0 or self.validation == null or self.sidecar == null or self.cells.len != 0 or self.trace != null) return error.InvalidFit;
            for (self.fit_inputs) |p| try local(p);
            try local(self.validation.?);
            if (self.options.shuffle) {
                if (self.sidecar.?.len != 0) return error.InvalidSidecar;
            } else try local(self.sidecar.?);
            return;
        }
        if (self.fit_inputs.len != 0 or self.sidecar != null or self.validation != null or self.role != self.source.role() or self.cells.len == 0 or (self.debug_id != null) != (self.source == .p6_debug)) return error.InvalidPartition;
        if ((self.mode == .trace) != (self.trace != null)) return error.BadTrace;
        if (self.mode == .trace) {
            try local(self.trace.?);
            if (self.n > 8192 or self.n < 2048 or self.cells.len != 1 or self.cells[0].arm != .a) return error.BadTrace;
        } else if (self.role == .calibration_fit) return error.FitOnly;
        for (self.cells, 0..) |v, i| {
            try v.check(self.role);
            if (self.greedy_budget > 0 and (v.oracle() or v.arm == .nv)) return error.UnsupportedGreedy;
            if (v.retention.intervention != .none and (self.source != .copy or self.n < 2048 or i == 0 or self.cells[0].oracle())) return error.NoPairedComparator;
            if (v.retention.intervention != .none and v.retention.cache_mib != self.cells[0].retention.cache_mib) return error.BadRetention;
            if (v.arm == .a1 and (i == 0 or self.cells[0].arm != .n8 or self.cells[0].chunk != v.chunk)) return error.NoPairedComparator;
            if ((v.arm == .p7) != (self.cells[0].arm == .p7)) return error.MixedModels;
            for (self.cells[0..i]) |p| if (std.mem.eql(u8, p.id, v.id)) return error.DuplicateJob;
            if (v.arm == .oracle_repair and self.source != .copy and self.source != .distractor and self.source != .paraphrase) return error.NoRequiredSpan;
        }
    }
};
test "P8-strict control identity, job permissions and sealed confirmation" {
    const t = std.testing;
    const job = Job{ .mode = .eval, .role = .confirm, .output = "zig-out/phase8/bad" };
    try t.expectError(error.ConfirmationSealed, job.check(.eval));
    try t.expectError(error.InvalidControl, (Cell{ .id = "x", .arm = .a1, .jump = true }).check(.dev));
    try t.expectError(error.OracleForbidden, (Cell{ .id = "x", .arm = .teacher_kv, .c = 4, .contract = .offline_oracle }).check(.calibration_val));
    try t.expectError(error.InvalidOutputPath, local("zig-out/phase8/../../docs/phase7_ledger.jsonl"));
    try t.expectError(error.BadGreedyBudget, (Job{ .mode = .eval, .greedy_budget = 513, .cells = &.{.{ .id = "n8", .arm = .n8 }}, .output = "zig-out/phase8/x" }).check(.eval));
    try t.expectError(error.OracleForbidden, (Cell{ .id = "test", .arm = .p7, .retention = .{ .intervention = .removed } }).check(.dev));
    try t.expectError(error.UnknownField, std.json.parseFromSliceLeaky(Job, t.allocator, "{\"drafter\":true}", .{}));
}
