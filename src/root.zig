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
pub const inkling2 = @import("inkling2/mod.zig");
pub const serve = @import("serve/mod.zig");
pub const cli = @import("cli.zig");
pub const build_options = @import("build_options");

test {
    _ = core.quant;
    _ = inkling2;
    _ = serve.muse_backend;
    _ = serve.responses;
    _ = serve.messages;
    _ = serve.inkling2_backend;
    _ = qwen38.dflash2;
}
