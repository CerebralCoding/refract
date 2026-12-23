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

test "P8-merged BPE keeps parent IDs, supplied role masks and every streamed token split" {
    const a = std.testing.allocator;
    const path = "../refract/zig-out/hf-cache/Qwen3.8-27B/tokenizer.json";
    var tok = r.model.BpeTokenizer.openFile(a, .cwd(), std.testing.io, path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer tok.deinit();
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for ([_][]const u8{
        "प्रश्न 中文 العربية 🚀 øæå",
        "fn foo(a: i32) i32 {\n    return a * 2;\n}\n",
        "<|im_start|>user\n天气<|im_end|>\n<|im_start|>assistant\n",
        "<tool_call>{\"name\":\"weather\",\"arguments\":{}}</tool_call>",
        "\xff\x80a\xc3",
    }) |bytes| {
        const ids = try tok.encode(a, bytes);
        defer a.free(ids);
        const mask = try a.alloc(u8, ids.len);
        defer a.free(mask);
        @memset(mask, @intFromBool(std.mem.startsWith(u8, bytes, "<tool_call>")));
        hash.update(std.mem.sliceAsBytes(ids));
        hash.update(mask);
        for (0..ids.len + 1) |i| {
            const left = try tok.decodeWithOptions(a, ids[0..i], .{ .skip_special_tokens = false });
            defer a.free(left);
            const right = try tok.decodeWithOptions(a, ids[i..], .{ .skip_special_tokens = false });
            defer a.free(right);
            try std.testing.expectEqualStrings(bytes[0..left.len], left);
            try std.testing.expectEqualStrings(bytes[left.len..], right);
        }
    }
    try std.testing.expectEqualStrings("82504bb4db78a92ca8fffc87a801907175b10d436acccd4c0295208d5989dc28", &std.fmt.bytesToHex(hash.finalResult(), .lower));
}
