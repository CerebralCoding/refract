pub const core = @import("core/mod.zig");
pub const metal = @import("metal/mod.zig");
pub const model = @import("model/mod.zig");
pub const probe = @import("metal/probe.zig");
pub const photon = @import("photon/mod.zig");
pub const generation = @import("generation/mod.zig");
pub const scheduler = @import("scheduler/mod.zig");
pub const reference = @import("reference/mod.zig");
pub const training = @import("training/mod.zig");
pub const conversion = @import("conversion/mod.zig");
pub const vision = @import("vision/mod.zig");
pub const qwen38 = @import("qwen38/mod.zig");
pub const qwen4 = @import("qwen4/mod.zig");
pub const muse = @import("muse/mod.zig");
pub const serve = @import("serve/mod.zig");
pub const cli = @import("cli.zig");
pub const build_options = @import("build_options");

test {
    _ = conversion.phase8;
    _ = conversion.phase8_evidence;
    _ = conversion.phase8_retention;
    _ = conversion.phase8_trace;
    _ = conversion.phase8_calibration;
    _ = conversion.phase8_contract;
    _ = conversion.phase8_lock;
    _ = qwen38.phase8_plan;
    _ = qwen38.phase8_pool;
    _ = qwen38.hybrid_photon;
    _ = core.quant;
    _ = serve.muse_backend;
    _ = qwen38.dflash2;
}
