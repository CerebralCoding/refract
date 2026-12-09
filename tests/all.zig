comptime {
    _ = @import("core_tensor_test.zig");
    _ = @import("metal_probe_test.zig");
    _ = @import("oracle_test.zig");
    _ = @import("model_io_test.zig");
    _ = @import("hiergen_test.zig");
    _ = @import("kernels_test.zig");
    _ = @import("recgen_test.zig");
    _ = @import("metal_parity_test.zig");
    _ = @import("training_test.zig");
    _ = @import("scheduler_test.zig");
    _ = @import("cli_e2e_test.zig");
    _ = @import("bpe_safetensors_test.zig");
    _ = @import("int8_nax_test.zig");
    _ = @import("int8_runtime_test.zig");
    _ = @import("conversion_test.zig");
    _ = @import("metal_train_test.zig");
    _ = @import("vision_v1_test.zig");
    _ = @import("vision_v2_test.zig");
    _ = @import("vision_v3_test.zig");
    _ = @import("vision_v4_v5_test.zig");
    _ = @import("swa_test.zig");
    _ = @import("rung2_test.zig");
    _ = @import("rung6_test.zig");
    _ = @import("rung7_test.zig");
    _ = @import("rung9_test.zig");
    _ = @import("rung10_test.zig");
}
