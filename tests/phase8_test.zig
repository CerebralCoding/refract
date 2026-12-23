const std = @import("std");
const r = @import("refract");
test "P8-directive row counts, strict arm configuration and sealed source" {
    const plan = r.qwen38.phase8_plan.Plan;
    const expect = std.testing.expectEqual;
    try expect(@as(usize, 33344), (try plan.init(131072, 4, 512)).deep);
    try expect(@as(usize, 1089), (try plan.init(2049, 4, 512)).deep);
    try expect(@as(usize, 2047), (try plan.init(2047, 4, 512)).deep);
    const contract = r.conversion.phase8_contract;
    try (contract.Cell{ .id = "a", .arm = .a, .c = 4, .mass = true, .jump = true }).check(.dev);
    try std.testing.expectError(error.InvalidControl, (contract.Cell{ .id = "bad", .arm = .n8, .mass = true }).check(.dev));
}
