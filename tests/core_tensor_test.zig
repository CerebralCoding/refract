const std = @import("std");
const testing = std.testing;
const refract = @import("refract");
const core = refract.core;

test "dtype sizes, alignment, validation, and bf16 round-trip" {
    try testing.expectEqual(@as(usize, 4), core.DType.f32.byteSize());
    try testing.expectEqual(@as(usize, 2), core.DType.f16.byteSize());
    try testing.expectEqual(@as(usize, 2), core.DType.bf16.byteSize());
    try testing.expectEqual(@as(usize, 4), core.DType.u32.byteSize());
    try testing.expectEqual(@as(usize, 4), core.DType.i32.byteSize());
    try testing.expectEqual(@as(usize, 1), core.DType.u8.byteSize());

    try testing.expectEqual(@as(usize, 4), core.DType.f32.alignment());
    try testing.expectEqual(@as(usize, 2), core.DType.f16.alignment());
    try testing.expectEqual(@as(usize, 2), core.DType.bf16.alignment());
    try testing.expectEqual(@as(usize, 1), core.DType.u8.alignment());
    try testing.expectEqual(@as(usize, 16), core.DType.f32.recommendedBufferAlignment());

    try testing.expectEqual(core.DType.bf16, try core.DType.fromName("bf16"));
    try testing.expectEqual(core.DType.i32, try core.DType.fromTag(4));
    try testing.expectError(error.UnsupportedDType, core.DType.fromTag(99));
    try testing.expectError(error.UnsupportedDType, core.DType.fromName("f64"));
    try testing.expectError(error.UnsupportedDType, core.DType.fromZigType(f64));

    const bf = core.Bf16.fromF32(1.5);
    try testing.expectEqual(@as(f32, 1.5), bf.toF32());
    const bf_neg = core.Bf16.fromF32(-3.25);
    try testing.expectEqual(@as(f32, -3.25), bf_neg.toF32());
}

test "shape rank bounds, empty tensors, and overflow checks" {
    const scalar = core.Shape.scalar();
    try testing.expectEqual(@as(usize, 1), try scalar.numel());
    try testing.expectEqual(@as(usize, 4), try scalar.byteSize(.f32));
    try testing.expect(!scalar.isEmpty());

    const empty = try core.Shape.init(&.{ 2, 0, 16 });
    try testing.expect(empty.isEmpty());
    try testing.expectEqual(@as(usize, 0), try empty.numel());
    try testing.expectEqual(@as(usize, 0), try empty.byteSize(.f32));

    const too_many_dims: [core.MAX_RANK + 1]usize = @splat(1);
    try testing.expectError(error.UnsupportedRank, core.Shape.init(&too_many_dims));

    // Product overflow in numel
    const huge = std.math.maxInt(usize) / 2 + 1;
    try testing.expectError(error.ShapeOverflow, core.Shape.init(&.{ huge, 2 }));

    // Valid numel that overflows when multiplied by f32 byte size (4)
    const half_max = std.math.maxInt(usize) / 2;
    const valid_numel_shape = try core.Shape.init(&.{half_max});
    try testing.expectEqual(half_max, try valid_numel_shape.numel());
    try testing.expectError(error.ByteSizeOverflow, valid_numel_shape.byteSize(.f32));
    try testing.expectEqual(half_max, try valid_numel_shape.byteSize(.u8));
}

test "strides contiguity, indexing, span overflow, and broadcasting" {
    const s = try core.Shape.init(&.{ 2, 3, 4 });
    const rm = try core.Strides.rowMajor(s);
    try testing.expectEqualSlices(usize, &.{ 12, 4, 1 }, rm.slice());
    try testing.expect(rm.isRowMajorContiguous(s));
    try testing.expectEqual(@as(usize, 24), try rm.requiredSpanElements(s));
    try testing.expectEqual(@as(usize, 1 * 12 + 2 * 4 + 3), try rm.elementOffset(s, &.{ 1, 2, 3 }));
    try testing.expectError(error.IndexOutOfBounds, rm.elementOffset(s, &.{ 2, 0, 0 }));

    // Size-1 dimension does not break contiguity even with arbitrary stride
    const s1 = try core.Shape.init(&.{ 2, 1, 4 });
    const weird_strides = try core.Strides.fromSlice(&.{ 4, 999, 1 });
    try testing.expect(weird_strides.isRowMajorContiguous(s1));

    // Non-contiguous stride
    const non_contig = try core.Strides.fromSlice(&.{ 1, 2, 6 });
    try testing.expect(!non_contig.isRowMajorContiguous(s));

    // Stride overflow protection
    const overflow_strides = try core.Strides.fromSlice(&.{ std.math.maxInt(usize), 1 });
    const s2 = try core.Shape.init(&.{ 3, 2 });
    try testing.expectError(error.StrideOverflow, overflow_strides.requiredSpanElements(s2));

    // Broadcasting
    const a = try core.Shape.init(&.{ 2, 1, 4 });
    const b = try core.Shape.init(&.{ 3, 4 });
    const bc = try a.broadcastWith(b);
    try testing.expectEqualSlices(usize, &.{ 2, 3, 4 }, bc.slice());

    const b_rm = try core.Strides.rowMajor(b);
    const b_bc_strides = try b_rm.broadcastTo(b, bc);
    try testing.expectEqualSlices(usize, &.{ 0, 4, 1 }, b_bc_strides.slice());

    const incompat = try core.Shape.init(&.{ 2, 5 });
    try testing.expectError(error.IncompatibleBroadcast, a.broadcastWith(incompat));
}

test "tensor descriptor alignment, backing validation, transpose, reshape, and slicing" {
    const desc = try core.TensorDesc.initContiguous(.f32, &.{ 4, 8 });
    try testing.expect(desc.isContiguous());
    try testing.expectEqual(@as(usize, 128), try desc.requiredBackingBytes());

    // Backing validation: aligned vs misaligned vs too small
    try desc.validateBacking(0x1000, 128);
    try testing.expectError(error.InvalidAlignment, desc.validateBacking(0x1004, 128));
    try testing.expectError(error.BufferTooSmall, desc.validateBacking(0x1000, 124));

    // Non-power-of-two alignment or below natural dtype alignment rejected
    const sh = try core.Shape.init(&.{4});
    const st = try core.Strides.rowMajor(sh);
    try testing.expectError(error.InvalidAlignment, core.TensorDesc.initStrided(.f32, sh, st, 0, 3));
    try testing.expectError(error.InvalidAlignment, core.TensorDesc.initStrided(.f32, sh, st, 0, 2));
    try testing.expectError(error.InvalidAlignment, core.TensorDesc.initStrided(.f32, sh, st, 2, 4));

    // Transpose creates non-contiguous view; reshape must reject non-contiguous
    const t = try desc.transpose(0, 1);
    try testing.expectEqualSlices(usize, &.{ 8, 4 }, t.shape.slice());
    try testing.expectEqualSlices(usize, &.{ 1, 8 }, t.strides.slice());
    try testing.expect(!t.isContiguous());
    try testing.expectError(error.NonContiguous, t.reshape(&.{32}));

    // Contiguous reshape succeeds when numel matches and rejects mismatch
    const r = try desc.reshape(&.{ 2, 16 });
    try testing.expectEqualSlices(usize, &.{ 2, 16 }, r.shape.slice());
    try testing.expectError(error.ElementCountMismatch, desc.reshape(&.{ 3, 10 }));

    // Axis slicing updates byte_offset and checks range
    const sl = try desc.sliceAxis(0, 1, 2);
    try testing.expectEqualSlices(usize, &.{ 2, 8 }, sl.shape.slice());
    try testing.expectEqual(@as(usize, 32), sl.byte_offset);
    try testing.expect(sl.isContiguous());
    try testing.expectError(error.InvalidSliceRange, desc.sliceAxis(0, 3, 2));
}

test "host tensor ownership, read-only enforcement, and zero-copy views" {
    var owned = try core.HostTensor.allocZeroed(testing.allocator, .f32, &.{ 3, 4 });
    defer owned.deinit();
    try testing.expectEqual(core.Ownership.owned, owned.ownership());

    const mut_slice = try owned.asSliceMut(f32);
    for (mut_slice, 0..) |*v, i| {
        v.* = @floatFromInt(i);
    }

    var ro_view = owned.viewConst();
    defer ro_view.deinit(); // safe no-op on borrowed view
    try testing.expectEqual(core.Ownership.borrowed_const, ro_view.ownership());
    try testing.expectError(error.ReadOnlyViolation, ro_view.asSliceMut(f32));
    try testing.expectError(error.ReadOnlyViolation, ro_view.viewMut());
    try testing.expectError(error.DTypeMismatch, ro_view.asSliceConst(u32));

    const ro_slice = try ro_view.asSliceConst(f32);
    try testing.expectEqual(@as(f32, 11.0), ro_slice[11]);

    // Subview along row 1 (elements 4..8)
    var row1 = try owned.subviewAxis(0, 1, 1);
    defer row1.deinit();
    try testing.expectEqual(core.Ownership.borrowed_mut, row1.ownership());
    const row1_vals = try row1.asSliceConst(f32);
    try testing.expectEqualSlices(f32, &.{ 4.0, 5.0, 6.0, 7.0 }, row1_vals);

    // Const external slice view
    const ext = [_]i32{ 10, 20, 30 };
    var ext_t = try core.HostTensor.fromSliceConst(i32, &ext, &.{3});
    try testing.expectError(error.ReadOnlyViolation, ext_t.asSliceMut(i32));
    try testing.expectEqualSlices(i32, &ext, try ext_t.asSliceConst(i32));
}
