const std = @import("std");
const c = @import("c_abi.zig");

pub const TimingSample = struct {
    label: []const u8,
    host_encode_ns: u64,
    host_submit_to_complete_ns: u64,
    kernel_schedule_duration_ns: u64,
    gpu_duration_ns: u64,
    dispatch_count: u32,
    gpu_timestamps_valid: bool,
};

pub const ProfileSummary = struct {
    sample_count: usize,
    total_dispatches: u64,
    total_host_encode_ns: u64,
    total_host_submit_to_complete_ns: u64,
    total_gpu_duration_ns: u64,
};

pub fn hostTimeNs() u64 {
    return c.refract_metal_host_time_ns();
}

pub fn secondsDeltaToNs(start_s: f64, end_s: f64) struct { ns: u64, valid: bool } {
    if (start_s <= 0.0 or end_s < start_s) {
        return .{ .ns = 0, .valid = false };
    }
    const delta_ns = (end_s - start_s) * 1_000_000_000.0;
    if (!std.math.isFinite(delta_ns) or delta_ns < 0.0) {
        return .{ .ns = 0, .valid = false };
    }
    return .{ .ns = @intFromFloat(delta_ns), .valid = true };
}

/// Lightweight per-submission profiler recording host submission vs GPU execution timings.
pub const Profiler = struct {
    pub const default_capacity: usize = 256;

    enabled: bool = true,
    count: usize = 0,
    dropped: usize = 0,
    entries: [default_capacity]TimingSample = undefined,

    pub fn init(enabled: bool) Profiler {
        return .{ .enabled = enabled };
    }

    pub fn reset(self: *Profiler) void {
        self.count = 0;
        self.dropped = 0;
    }

    pub fn record(self: *Profiler, sample: TimingSample) void {
        if (!self.enabled) return;
        if (self.count < self.entries.len) {
            self.entries[self.count] = sample;
            self.count += 1;
        } else {
            self.dropped += 1;
        }
    }

    pub fn samples(self: *const Profiler) []const TimingSample {
        return self.entries[0..self.count];
    }

    pub fn summary(self: *const Profiler) ProfileSummary {
        var out = ProfileSummary{
            .sample_count = self.count,
            .total_dispatches = 0,
            .total_host_encode_ns = 0,
            .total_host_submit_to_complete_ns = 0,
            .total_gpu_duration_ns = 0,
        };
        for (self.samples()) |s| {
            out.total_dispatches += s.dispatch_count;
            out.total_host_encode_ns += s.host_encode_ns;
            out.total_host_submit_to_complete_ns += s.host_submit_to_complete_ns;
            out.total_gpu_duration_ns += s.gpu_duration_ns;
        }
        return out;
    }
};
