const std = @import("std");
const Io = std.Io;
const config_mod = @import("config.zig");
const rfrt_io = @import("rfrt_io.zig");
const qwen38 = @import("../qwen38/mod.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Qwen4Config = config_mod.Qwen4Config;
const Q4DType = rfrt_io.Q4DType;
const Q4Residency = rfrt_io.Q4Residency;
const Q4TensorEntry = rfrt_io.Q4TensorEntry;
const AFFINE_GROUP_SIZE = config_mod.AFFINE_GROUP_SIZE;

const STREAM_BUF_BYTES: usize = 64 * 1024 * 1024;

pub const ConvertReport = struct {
    total_tensors: usize,
    gpu_tensors: usize,
    host_mmap_tensors: usize,
    gpu_bytes: u64,
    host_mmap_bytes: u64,
    file_size: u64,
    has_ple: bool,
    has_mtp: bool,
    has_vision: bool,
    mtp_norms_folded: bool,
    elapsed_ms: f64,
};

const ShardTensorLoc = struct {
    shard_idx: usize,
    dtype: SrcDType,
    rank: u8,
    dims: [5]usize,
    file_offset: u64,
    byte_len: u64,
};

const SrcDType = enum {
    f32,
    f16,
    bf16,
    u8,
    u32,

    fn fromStr(s: []const u8) !SrcDType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        return error.UnsupportedDType;
    }

    fn byteSize(self: SrcDType) usize {
        return switch (self) {
            .u8 => 1,
            .f16, .bf16 => 2,
            .f32, .u32 => 4,
        };
    }
};

const OpenShard = struct {
    file: Io.File,
    payload_offset: u64,
};

const StreamingSafetensorsIndex = struct {
    allocator: std.mem.Allocator,
    io: Io,
    shards: std.ArrayList(OpenShard) = .empty,
    tensors: std.StringHashMap(ShardTensorLoc),
    owned_names: std.ArrayList([]u8) = .empty,

    fn init(allocator: std.mem.Allocator, io: Io) StreamingSafetensorsIndex {
        return .{
            .allocator = allocator,
            .io = io,
            .tensors = std.StringHashMap(ShardTensorLoc).init(allocator),
        };
    }

    fn deinit(self: *StreamingSafetensorsIndex) void {
        for (self.shards.items) |*s| s.file.close(self.io);
        self.shards.deinit(self.allocator);
        self.tensors.deinit();
        for (self.owned_names.items) |n| self.allocator.free(n);
        self.owned_names.deinit(self.allocator);
    }

    fn addSafetensorsFile(self: *StreamingSafetensorsIndex, dir: Io.Dir, path: []const u8) !void {
        var file = try dir.openFile(self.io, path, .{});
        errdefer file.close(self.io);

        var len_buf: [8]u8 = undefined;
        try rfrt_io.readExactAt(&file, self.io, 0, &len_buf);
        const hdr_len = std.mem.readInt(u64, &len_buf, .little);
        if (hdr_len == 0 or hdr_len > 100 * 1024 * 1024) return error.InvalidHeader;

        const hdr_bytes = try self.allocator.alloc(u8, @intCast(hdr_len));
        defer self.allocator.free(hdr_bytes);
        try rfrt_io.readExactAt(&file, self.io, 8, hdr_bytes);

        const payload_offset: u64 = 8 + hdr_len;
        const shard_idx = self.shards.items.len;
        try self.shards.append(self.allocator, .{ .file = file, .payload_offset = payload_offset });

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, hdr_bytes, .{}) catch return error.InvalidHeader;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidHeader;

        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) return error.InvalidHeader;
            const obj = kv.value_ptr.*.object;

            const dt_v = obj.get("dtype") orelse return error.InvalidHeader;
            if (dt_v != .string) return error.InvalidHeader;
            const dtype = try SrcDType.fromStr(dt_v.string);

            const sh_v = obj.get("shape") orelse return error.InvalidHeader;
            if (sh_v != .array or sh_v.array.items.len == 0 or sh_v.array.items.len > 5) return error.InvalidHeader;
            var dims: [5]usize = .{ 0, 0, 0, 0, 0 };
            for (sh_v.array.items, 0..) |d_v, i| {
                if (d_v != .integer or d_v.integer < 0) return error.InvalidHeader;
                dims[i] = @intCast(d_v.integer);
            }

            const off_v = obj.get("data_offsets") orelse return error.InvalidHeader;
            if (off_v != .array or off_v.array.items.len != 2) return error.InvalidHeader;
            const start: u64 = @intCast(off_v.array.items[0].integer);
            const end: u64 = @intCast(off_v.array.items[1].integer);
            if (end < start) return error.InvalidHeader;

            const name_copy = try self.allocator.dupe(u8, key);
            errdefer self.allocator.free(name_copy);
            const gop = try self.tensors.getOrPut(name_copy);
            if (gop.found_existing) {
                self.allocator.free(name_copy);
                continue;
            }
            try self.owned_names.append(self.allocator, name_copy);
            gop.value_ptr.* = .{
                .shard_idx = shard_idx,
                .dtype = dtype,
                .rank = @intCast(sh_v.array.items.len),
                .dims = dims,
                .file_offset = payload_offset + start,
                .byte_len = end - start,
            };
        }
    }

    fn openMlxDir(allocator: std.mem.Allocator, dir: Io.Dir, io: Io, dir_path: []const u8) !StreamingSafetensorsIndex {
        var idx = StreamingSafetensorsIndex.init(allocator, io);
        errdefer idx.deinit();

        const index_path = try std.fs.path.join(allocator, &.{ dir_path, "model.safetensors.index.json" });
        defer allocator.free(index_path);

        const index_bytes = try dir.readFileAlloc(io, index_path, allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(index_bytes);

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, index_bytes, .{}) catch return error.InvalidIndexJson;
        defer parsed.deinit();
        const wm = (parsed.value.object.get("weight_map") orelse return error.InvalidIndexJson).object;

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var shard_files: std.ArrayList([]const u8) = .empty;
        defer shard_files.deinit(allocator);

        var it = wm.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* != .string) return error.InvalidIndexJson;
            const sf = kv.value_ptr.*.string;
            const gop = try seen.getOrPut(sf);
            if (!gop.found_existing) {
                try shard_files.append(allocator, sf);
            }
        }
        std.mem.sort([]const u8, shard_files.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        for (shard_files.items) |sf| {
            const full = try std.fs.path.join(allocator, &.{ dir_path, sf });
            defer allocator.free(full);
            try idx.addSafetensorsFile(dir, full);
        }
        return idx;
    }

    fn get(self: *const StreamingSafetensorsIndex, name: []const u8) ?ShardTensorLoc {
        return self.tensors.get(name);
    }

    fn readAlloc(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc) ![]u8 {
        const buf = try self.allocator.alloc(u8, @intCast(loc.byte_len));
        errdefer self.allocator.free(buf);
        try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, loc.file_offset, buf);
        return buf;
    }

    fn streamCopyTo(self: *StreamingSafetensorsIndex, loc: ShardTensorLoc, dst_file: *Io.File, dst_offset: u64, scratch: []u8) !void {
        var remaining: u64 = loc.byte_len;
        var src_off: u64 = loc.file_offset;
        var out_off: u64 = dst_offset;
        while (remaining > 0) {
            const chunk: usize = @intCast(@min(remaining, @as(u64, scratch.len)));
            try rfrt_io.readExactAt(&self.shards.items[loc.shard_idx].file, self.io, src_off, scratch[0..chunk]);
            try rfrt_io.writeExactAt(dst_file, self.io, out_off, scratch[0..chunk]);
            src_off += chunk;
            out_off += chunk;
            remaining -= chunk;
        }
    }
};

const PlanSource = union(enum) {
    direct: ShardTensorLoc,
    owned_bytes: []u8,
};

const PlannedTensor = struct {
    entry: Q4TensorEntry,
    src: PlanSource,
};

/// Streaming conversion of an MLX 8-bit affine group-64 `Qwen4-35B-A3B` directory into a single
/// unified `.rfrt` v1 file (`arch_tag = "qwen4-moe"`), preserving exact 8-bit affine group-64
/// weights + BF16 scales/biases, optional vision tower (FP16), optional MTP head, and CPU-mmap Engram tables.
pub fn convertMlxDirToRfrt(
    allocator: std.mem.Allocator,
    dir: Io.Dir,
    io: Io,
    src_dir: []const u8,
    out_rfrt_path: []const u8,
) !ConvertReport {
    const t0 = Io.Clock.awake.now(io);

    var cfg = try Qwen4Config.parseFromDir(allocator, dir, io, src_dir);
    defer cfg.deinit();

    var idx = try StreamingSafetensorsIndex.openMlxDir(allocator, dir, io, src_dir);
    defer idx.deinit();

    const has_mtp_weights = idx.get("mtp.fc_hidden.weight") != null;
    cfg.has_mtp = has_mtp_weights;
    const has_vision_weights = idx.get("model.vision_tower.patch_embed.proj.weight") != null;
    cfg.has_vision = has_vision_weights;
    const has_ple_weights = cfg.has_ple and (idx.get("model.layers.1.ple.key_proj.weight") != null);
    cfg.has_ple = has_ple_weights;

    // Detect whether `mtp` norms are stored as raw `w` (mean ~ 0.0 -> need `1 + w`) or already folded (mean ~ 1.0).
    // Check `mtp.layers.0.self_attn.q_norm.weight` (not `pre_fc_norm_embedding`, which naturally has small positive
    // folded weights ~0.14 because embeddings have larger magnitude than hidden states).
    var mtp_fold_one = false;
    if (has_mtp_weights) {
        const probe_name = if (idx.get("mtp.layers.0.self_attn.q_norm.weight") != null)
            "mtp.layers.0.self_attn.q_norm.weight"
        else
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight";
        if (idx.get(probe_name)) |loc| {
            const raw = try idx.readAlloc(loc);
            defer allocator.free(raw);
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            var sum: f64 = 0.0;
            for (u16s) |b| sum += config_mod.bf16ToF32(b);
            const mean = sum / @as(f64, @floatFromInt(u16s.len));
            mtp_fold_one = mean < 0.5;
        }
    }

    var plan: std.ArrayList(PlannedTensor) = .empty;
    defer {
        for (plan.items) |it| {
            switch (it.src) {
                .owned_bytes => |b| allocator.free(b),
                .direct => {},
            }
        }
        plan.deinit(allocator);
    }

    const Planner = struct {
        alloc: std.mem.Allocator,
        idx: *StreamingSafetensorsIndex,
        plan: *std.ArrayList(PlannedTensor),

        fn addDirect(
            self: *@This(),
            dst_name: []const u8,
            src_name: []const u8,
            dtype: Q4DType,
            res: Q4Residency,
            dims: []const usize,
        ) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var expected_bytes: u64 = dtype.byteSize();
            for (dims) |d| expected_bytes *= @as(u64, d);
            if (loc.byte_len != expected_bytes) return error.TensorShapeMismatch;
            const entry = try Q4TensorEntry.init(dst_name, dtype, res, dims, 0, loc.byte_len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .direct = loc } });
        }

        fn addAffine(
            self: *@This(),
            dst_prefix: []const u8,
            src_prefix: []const u8,
            res: Q4Residency,
            rows: usize,
            cols: usize,
        ) !void {
            const groups = cols / AFFINE_GROUP_SIZE;
            var db: [128]u8 = undefined;
            var sb: [160]u8 = undefined;
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.weight", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable,
                .u8,
                res,
                &.{ rows, cols },
            );
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.scales", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable,
                .bf16,
                res,
                &.{ rows, groups },
            );
            try self.addDirect(
                std.fmt.bufPrint(&db, "{s}.biases", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable,
                .bf16,
                res,
                &.{ rows, groups },
            );
        }

        fn addNormBf16(self: *@This(), dst_name: []const u8, src_name: []const u8, len: usize, fold_one: bool) !void {
            if (!fold_one) {
                return self.addDirect(dst_name, src_name, .bf16, .gpu, &.{len});
            }
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            if (loc.byte_len != len * 2) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            errdefer self.alloc.free(raw);
            const u16s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            for (u16s) |*b| {
                b.* = config_mod.f32ToBf16(1.0 + config_mod.bf16ToF32(b.*));
            }
            const entry = try Q4TensorEntry.init(dst_name, .bf16, .gpu, &.{len}, 0, raw.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = raw } });
        }

        /// Dequantizes a single-row `[1, cols]` affine-g64 or BF16 vector into BF16 `[cols]`.
        fn addSharedExpertGateBf16(self: *@This(), dst_name: []const u8, src_prefix: []const u8, cols: usize) !void {
            var sb: [160]u8 = undefined;
            const w_name = std.fmt.bufPrint(&sb, "{s}.weight", .{src_prefix}) catch unreachable;
            const w_loc = self.idx.get(w_name) orelse return error.MissingTensor;
            if (w_loc.dtype == .bf16) {
                return self.addDirect(dst_name, w_name, .bf16, .gpu, &.{cols});
            }
            // Affine g64 `[1, cols]` -> dequantize to BF16 `[cols]`
            const s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
            const w_bytes = try self.idx.readAlloc(w_loc);
            defer self.alloc.free(w_bytes);
            const s_bytes = try self.idx.readAlloc(s_loc);
            defer self.alloc.free(s_bytes);
            const b_bytes = try self.idx.readAlloc(b_loc);
            defer self.alloc.free(b_bytes);

            const s_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, s_bytes));
            const b_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, b_bytes));
            const out_bytes = try self.alloc.alloc(u8, cols * 2);
            errdefer self.alloc.free(out_bytes);
            const groups = cols / AFFINE_GROUP_SIZE;
            for (0..groups) |g| {
                const s = config_mod.bf16ToF32(s_u16[g]);
                const b = config_mod.bf16ToF32(b_u16[g]);
                for (0..AFFINE_GROUP_SIZE) |j| {
                    const idx_col = g * AFFINE_GROUP_SIZE + j;
                    const bv = config_mod.f32ToBf16(@as(f32, @floatFromInt(w_bytes[idx_col])) * s + b);
                    std.mem.writeInt(u16, out_bytes[idx_col * 2 ..][0..2], bv, .little);
                }
            }
            const entry = try Q4TensorEntry.init(dst_name, .bf16, .gpu, &.{cols}, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }

        /// Converts a hyper-connection block; if `block_inject_weight.weight` is separate (e.g. MTP),
        /// quantizes its `[hc_count, hc_dim]` BF16 rows to affine-g64 and appends them to `down`.
        fn addHc(self: *@This(), dst_prefix: []const u8, src_prefix: []const u8, c: *const Qwen4Config, use_combine: bool, fold_norm: bool) !void {
            const hc_dim = c.hcDim();
            const lr = c.hc_lowrank;
            const groups = hc_dim / AFFINE_GROUP_SIZE;
            var db: [128]u8 = undefined;
            var sb: [160]u8 = undefined;

            try self.addNormBf16(
                std.fmt.bufPrint(&db, "{s}.hc_norm", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.hc_norm.weight", .{src_prefix}) catch unreachable,
                hc_dim,
                fold_norm,
            );

            const inject_name = std.fmt.bufPrint(&sb, "{s}.block_inject_weight.weight", .{src_prefix}) catch unreachable;
            if (use_combine and self.idx.get(inject_name) != null) {
                const inj_loc = self.idx.get(inject_name).?;
                const down_w_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.weight", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                const down_s_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.scales", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;
                const down_b_loc = self.idx.get(std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down.biases", .{src_prefix}) catch unreachable) orelse return error.MissingTensor;

                const inj_raw = try self.idx.readAlloc(inj_loc);
                defer self.alloc.free(inj_raw);
                const inj_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, inj_raw));
                const inj_f32 = try self.alloc.alloc(f32, c.hc_count * hc_dim);
                defer self.alloc.free(inj_f32);
                for (inj_u16, 0..) |b, i| inj_f32[i] = config_mod.bf16ToF32(b);
                var inj_q = try config_mod.AffineG64HostMatrix.quantizeFromF32(self.alloc, inj_f32, c.hc_count, hc_dim);
                defer inj_q.deinit(self.alloc);

                const total_rows = lr + c.hc_count;
                const merged_w = try self.alloc.alloc(u8, total_rows * hc_dim);
                errdefer self.alloc.free(merged_w);
                const merged_s = try self.alloc.alloc(u8, total_rows * groups * 2);
                errdefer self.alloc.free(merged_s);
                const merged_b = try self.alloc.alloc(u8, total_rows * groups * 2);
                errdefer self.alloc.free(merged_b);

                const dw_raw = try self.idx.readAlloc(down_w_loc);
                defer self.alloc.free(dw_raw);
                const ds_raw = try self.idx.readAlloc(down_s_loc);
                defer self.alloc.free(ds_raw);
                const db_raw = try self.idx.readAlloc(down_b_loc);
                defer self.alloc.free(db_raw);

                @memcpy(merged_w[0..dw_raw.len], dw_raw);
                @memcpy(merged_w[dw_raw.len..], inj_q.weight);
                @memcpy(merged_s[0..ds_raw.len], ds_raw);
                @memcpy(merged_s[ds_raw.len..], std.mem.sliceAsBytes(inj_q.scales));
                @memcpy(merged_b[0..db_raw.len], db_raw);
                @memcpy(merged_b[db_raw.len..], std.mem.sliceAsBytes(inj_q.biases));

                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.down.weight", .{dst_prefix}) catch unreachable, .u8, .gpu, &.{ total_rows, hc_dim }, 0, merged_w.len),
                    .src = .{ .owned_bytes = merged_w },
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.down.scales", .{dst_prefix}) catch unreachable, .bf16, .gpu, &.{ total_rows, groups }, 0, merged_s.len),
                    .src = .{ .owned_bytes = merged_s },
                });
                try self.plan.append(self.alloc, .{
                    .entry = try Q4TensorEntry.init(std.fmt.bufPrint(&db, "{s}.down.biases", .{dst_prefix}) catch unreachable, .bf16, .gpu, &.{ total_rows, groups }, 0, merged_b.len),
                    .src = .{ .owned_bytes = merged_b },
                });
            } else {
                const down_rows = lr + (if (use_combine) c.hc_count else 0);
                try self.addAffine(
                    std.fmt.bufPrint(&db, "{s}.down", .{dst_prefix}) catch unreachable,
                    std.fmt.bufPrint(&sb, "{s}.input_mix_weight_down", .{src_prefix}) catch unreachable,
                    .gpu,
                    down_rows,
                    hc_dim,
                );
            }

            try self.addAffine(
                std.fmt.bufPrint(&db, "{s}.up", .{dst_prefix}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.input_mix_weight_up", .{src_prefix}) catch unreachable,
                .gpu,
                hc_dim,
                lr,
            );
        }

        fn addLayer(self: *@This(), dst_pfx: []const u8, src_pfx: []const u8, c: *const Qwen4Config, lt: config_mod.LayerType, fold_norms: bool) !void {
            const d = c.hidden_size;
            var db: [128]u8 = undefined;
            var sb: [160]u8 = undefined;

            try self.addHc(
                std.fmt.bufPrint(&db, "{s}.attn_hc", .{dst_pfx}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.attn_hyper_connection", .{src_pfx}) catch unreachable,
                c,
                true,
                fold_norms,
            );

            switch (lt) {
                .linear_attention => {
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.gdn.qkv", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_qkv", .{src_pfx}) catch unreachable, .gpu, c.gdnConvDim(), d);
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.gdn.z", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_z", .{src_pfx}) catch unreachable, .gpu, c.gdnValueDim(), d);
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.gdn.b", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_b", .{src_pfx}) catch unreachable, .gpu, c.linear_num_value_heads, d);
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.gdn.a", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.in_proj_a", .{src_pfx}) catch unreachable, .gpu, c.linear_num_value_heads, d);
                    try self.addDirect(std.fmt.bufPrint(&db, "{s}.gdn.conv1d", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.conv1d.weight", .{src_pfx}) catch unreachable, .bf16, .gpu, &.{ c.gdnConvDim(), c.linear_conv_kernel_dim });
                    try self.addDirect(std.fmt.bufPrint(&db, "{s}.gdn.dt_bias", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.dt_bias", .{src_pfx}) catch unreachable, .bf16, .gpu, &.{c.linear_num_value_heads});
                    try self.addDirect(std.fmt.bufPrint(&db, "{s}.gdn.a_log", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.A_log", .{src_pfx}) catch unreachable, .bf16, .gpu, &.{c.linear_num_value_heads});
                    try self.addDirect(std.fmt.bufPrint(&db, "{s}.gdn.norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.norm.weight", .{src_pfx}) catch unreachable, .bf16, .gpu, &.{c.linear_value_head_dim});
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.gdn.out", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.linear_attn.out_proj", .{src_pfx}) catch unreachable, .gpu, d, c.gdnValueDim());
                },
                .full_attention => {
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.attn.q", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.q_proj", .{src_pfx}) catch unreachable, .gpu, c.qProjOutDim(), d);
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.attn.k", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.k_proj", .{src_pfx}) catch unreachable, .gpu, c.kvDim(), d);
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.attn.v", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.v_proj", .{src_pfx}) catch unreachable, .gpu, c.kvDim(), d);
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.attn.o", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.o_proj", .{src_pfx}) catch unreachable, .gpu, d, c.qDim());
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.q_norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.q_norm.weight", .{src_pfx}) catch unreachable, c.head_dim, fold_norms);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.k_norm", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.k_norm.weight", .{src_pfx}) catch unreachable, c.head_dim, fold_norms);
                    try self.addAffine(std.fmt.bufPrint(&db, "{s}.attn.idx_qk", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.index_qk_proj", .{src_pfx}) catch unreachable, .gpu, c.indexerProjOutDim(), d);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.idx_qn", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.q_layernorm.weight", .{src_pfx}) catch unreachable, c.indexer_head_dim, fold_norms);
                    try self.addNormBf16(std.fmt.bufPrint(&db, "{s}.attn.idx_kn", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.self_attn.indexer.k_layernorm.weight", .{src_pfx}) catch unreachable, c.indexer_head_dim, fold_norms);
                },
            }

            try self.addHc(
                std.fmt.bufPrint(&db, "{s}.mlp_hc", .{dst_pfx}) catch unreachable,
                std.fmt.bufPrint(&sb, "{s}.mlp_hyper_connection", .{src_pfx}) catch unreachable,
                c,
                true,
                fold_norms,
            );
            try self.addDirect(std.fmt.bufPrint(&db, "{s}.moe.gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.gate.weight", .{src_pfx}) catch unreachable, .bf16, .gpu, &.{ c.num_experts, d });
            try self.addAffine(std.fmt.bufPrint(&db, "{s}.moe.exp_gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.gate_proj", .{src_pfx}) catch unreachable, .gpu, c.num_experts * c.moe_intermediate_size, d);
            try self.addAffine(std.fmt.bufPrint(&db, "{s}.moe.exp_up", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.up_proj", .{src_pfx}) catch unreachable, .gpu, c.num_experts * c.moe_intermediate_size, d);
            try self.addAffine(std.fmt.bufPrint(&db, "{s}.moe.exp_down", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.switch_mlp.down_proj", .{src_pfx}) catch unreachable, .gpu, c.num_experts * d, c.moe_intermediate_size);
            try self.addAffine(std.fmt.bufPrint(&db, "{s}.moe.sh_gate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.gate_proj", .{src_pfx}) catch unreachable, .gpu, c.shared_expert_intermediate_size, d);
            try self.addAffine(std.fmt.bufPrint(&db, "{s}.moe.sh_up", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.up_proj", .{src_pfx}) catch unreachable, .gpu, c.shared_expert_intermediate_size, d);
            try self.addAffine(std.fmt.bufPrint(&db, "{s}.moe.sh_down", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert.down_proj", .{src_pfx}) catch unreachable, .gpu, d, c.shared_expert_intermediate_size);
            try self.addSharedExpertGateBf16(std.fmt.bufPrint(&db, "{s}.moe.sh_egate", .{dst_pfx}) catch unreachable, std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert_gate", .{src_pfx}) catch unreachable, d);
        }

        fn addBf16AsF16(self: *@This(), dst_name: []const u8, src_name: []const u8, dims: []const usize) !void {
            const loc = self.idx.get(src_name) orelse return error.MissingTensor;
            var numel: usize = 1;
            for (dims) |d| numel *= d;
            if (loc.byte_len != numel * loc.dtype.byteSize()) return error.TensorShapeMismatch;
            const raw = try self.idx.readAlloc(loc);
            defer self.alloc.free(raw);
            const out_bytes = try self.alloc.alloc(u8, numel * 2);
            errdefer self.alloc.free(out_bytes);
            switch (loc.dtype) {
                .bf16 => {
                    for (0..numel) |i| {
                        const b = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                        const h: f16 = @floatCast(config_mod.bf16ToF32(b));
                        std.mem.writeInt(u16, out_bytes[i * 2 ..][0..2], @bitCast(h), .little);
                    }
                },
                .f16 => @memcpy(out_bytes, raw),
                .f32 => {
                    for (0..numel) |i| {
                        const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                        const h: f16 = @floatCast(v);
                        std.mem.writeInt(u16, out_bytes[i * 2 ..][0..2], @bitCast(h), .little);
                    }
                },
                else => return error.UnsupportedDType,
            }
            const entry = try Q4TensorEntry.init(dst_name, .f16, .gpu, dims, 0, out_bytes.len);
            try self.plan.append(self.alloc, .{ .entry = entry, .src = .{ .owned_bytes = out_bytes } });
        }
    };

    var p = Planner{ .alloc = allocator, .idx = &idx, .plan = &plan };

    // 1. Zone 0 (GPU weights): embed_tokens, 40 layers, PLE projections, hc_mixer, lm_head, MTP, vision
    try p.addAffine("embed_tokens", "model.embed_tokens", .gpu, cfg.vocab_size, cfg.hidden_size);

    var d_pfx: [32]u8 = undefined;
    var s_pfx: [64]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        const dp = std.fmt.bufPrint(&d_pfx, "L{d}", .{li}) catch unreachable;
        const sp = std.fmt.bufPrint(&s_pfx, "model.layers.{d}", .{li}) catch unreachable;
        try p.addLayer(dp, sp, &cfg, cfg.layer_types[li], false);
    }

    if (cfg.has_ple) {
        const ple_sp = std.fmt.bufPrint(&s_pfx, "model.layers.{d}.ple", .{cfg.ple_layer_idx}) catch unreachable;
        var sb: [160]u8 = undefined;
        try p.addAffine("ple.key_proj", std.fmt.bufPrint(&sb, "{s}.key_proj", .{ple_sp}) catch unreachable, .gpu, cfg.hcDim(), cfg.ple_embed_dim);
        try p.addAffine("ple.value_proj", std.fmt.bufPrint(&sb, "{s}.value_proj", .{ple_sp}) catch unreachable, .gpu, cfg.hidden_size, cfg.ple_embed_dim);
        try p.addNormBf16("ple.norm_key", std.fmt.bufPrint(&sb, "{s}.norm_key.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), false);
        try p.addNormBf16("ple.norm_query", std.fmt.bufPrint(&sb, "{s}.norm_query.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), false);
        try p.addNormBf16("ple.norm_conv", std.fmt.bufPrint(&sb, "{s}.norm_conv.weight", .{ple_sp}) catch unreachable, cfg.hcDim(), false);
        try p.addDirect("ple.conv1d", std.fmt.bufPrint(&sb, "{s}.conv1d.weight", .{ple_sp}) catch unreachable, .bf16, .gpu, &.{ cfg.hcDim(), cfg.ple_conv_kernel_size });
    }

    try p.addHc("hc_mixer", "model.hyper_connection_mixer", &cfg, false, false);
    if (!cfg.tie_word_embeddings) {
        try p.addAffine("lm_head", "lm_head", .gpu, cfg.vocab_size, cfg.hidden_size);
    }

    if (cfg.has_mtp) {
        try p.addNormBf16("mtp.pre_fc_norm_emb", "mtp.pre_fc_norm_embedding.weight", cfg.hidden_size, mtp_fold_one);
        try p.addNormBf16("mtp.pre_fc_norm_hid", "mtp.pre_fc_norm_hidden.weight", cfg.hcDim(), mtp_fold_one);
        try p.addAffine("mtp.fc_emb", "mtp.fc_embedding", .gpu, cfg.hidden_size, cfg.hidden_size);
        try p.addAffine("mtp.fc_hid", "mtp.fc_hidden", .gpu, cfg.hidden_size, cfg.hidden_size);
        try p.addLayer("mtp.L0", "mtp.layers.0", &cfg, .full_attention, mtp_fold_one);
        try p.addHc("mtp.hc_mixer", "mtp.hyper_connection_mixer", &cfg, false, mtp_fold_one);
    }

    if (cfg.has_vision) {
        const vc = cfg.vision_config;
        const vd = vc.hidden_size;
        const vff = vc.intermediate_size;
        const patch_in = vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size;
        const merge_dim = vd * vc.spatial_merge_size * vc.spatial_merge_size;
        try p.addBf16AsF16("vision.patch_embed.w", "model.vision_tower.patch_embed.proj.weight", &.{ vd, patch_in });
        try p.addBf16AsF16("vision.patch_embed.b", "model.vision_tower.patch_embed.proj.bias", &.{vd});
        try p.addBf16AsF16("vision.pos_embed", "model.vision_tower.pos_embed.weight", &.{ vc.num_position_embeddings, vd });
        var vb: [128]u8 = undefined;
        var vs: [160]u8 = undefined;
        for (0..vc.depth) |bi| {
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.n1.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.norm1.weight", .{bi}) catch unreachable, &.{vd});
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.n1.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.norm1.bias", .{bi}) catch unreachable, &.{vd});
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.attn.qkv.weight", .{bi}) catch unreachable, &.{ 3 * vd, vd });
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.qkv.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.attn.qkv.bias", .{bi}) catch unreachable, &.{3 * vd});
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.proj.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.attn.proj.weight", .{bi}) catch unreachable, &.{ vd, vd });
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.proj.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.attn.proj.bias", .{bi}) catch unreachable, &.{vd});
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.n2.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.norm2.weight", .{bi}) catch unreachable, &.{vd});
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.n2.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.norm2.bias", .{bi}) catch unreachable, &.{vd});
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.mlp.linear_fc1.weight", .{bi}) catch unreachable, &.{ vff, vd });
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.fc1.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.mlp.linear_fc1.bias", .{bi}) catch unreachable, &.{vff});
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.w", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.mlp.linear_fc2.weight", .{bi}) catch unreachable, &.{ vd, vff });
            try p.addBf16AsF16(std.fmt.bufPrint(&vb, "vision.B{d}.fc2.b", .{bi}) catch unreachable, std.fmt.bufPrint(&vs, "model.vision_tower.blocks.{d}.mlp.linear_fc2.bias", .{bi}) catch unreachable, &.{vd});
        }
        try p.addBf16AsF16("vision.merger.norm.w", "model.vision_tower.merger.norm.weight", &.{vd});
        try p.addBf16AsF16("vision.merger.norm.b", "model.vision_tower.merger.norm.bias", &.{vd});
        try p.addBf16AsF16("vision.merger.fc1.w", "model.vision_tower.merger.linear_fc1.weight", &.{ merge_dim, merge_dim });
        try p.addBf16AsF16("vision.merger.fc1.b", "model.vision_tower.merger.linear_fc1.bias", &.{merge_dim});
        try p.addBf16AsF16("vision.merger.fc2.w", "model.vision_tower.merger.linear_fc2.weight", &.{ vc.out_hidden_size, merge_dim });
        try p.addBf16AsF16("vision.merger.fc2.b", "model.vision_tower.merger.linear_fc2.bias", &.{vc.out_hidden_size});
    }

    // 2. Zone 1 (CPU-mmap Engram tables — placed at the end of the file, 4KB aligned!)
    if (cfg.has_ple) {
        const hash_spec = config_mod.EngramHashSpec.init(&cfg, 0);
        const n_heads = cfg.ngramHeads();
        const hdim = cfg.ngramHeadDim();
        var db: [128]u8 = undefined;
        var sb: [160]u8 = undefined;
        for (0..n_heads) |h| {
            const rows: usize = @intCast(hash_spec.head_vocab_sizes[h]);
            try p.addAffine(
                std.fmt.bufPrint(&db, "ple.ngram.{d}", .{h}) catch unreachable,
                std.fmt.bufPrint(&sb, "model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}", .{ cfg.ple_layer_idx, h }) catch unreachable,
                .host_mmap,
                rows,
                hdim,
            );
        }
    }

    // 3. Assign aligned offsets & build header + tensor table + SHA-256 digest
    const table_bytes: u64 = @as(u64, plan.items.len) * rfrt_io.Q4_ENTRY_BYTES;
    const data_offset = rfrt_io.alignUp(rfrt_io.Q4_HEADER_BYTES + table_bytes, rfrt_io.Q4_ZONE_ALIGN);
    var cur_off = data_offset;
    var entered_host_zone = false;
    var gpu_count: usize = 0;
    var host_count: usize = 0;
    var gpu_bytes: u64 = 0;
    var host_bytes: u64 = 0;

    for (plan.items) |*it| {
        if (it.entry.residency == .host_mmap and !entered_host_zone) {
            cur_off = rfrt_io.alignUp(cur_off, rfrt_io.Q4_ZONE_ALIGN);
            entered_host_zone = true;
        } else {
            cur_off = rfrt_io.alignUp(cur_off, rfrt_io.Q4_TENSOR_ALIGN);
        }
        it.entry.data_offset = cur_off;
        cur_off += it.entry.byte_len;
        if (it.entry.residency == .gpu) {
            gpu_count += 1;
            gpu_bytes += it.entry.byte_len;
        } else {
            host_count += 1;
            host_bytes += it.entry.byte_len;
        }
    }
    const trailer_offset = rfrt_io.alignUp(cur_off, rfrt_io.Q4_TENSOR_ALIGN);
    const file_size = trailer_offset + rfrt_io.Q4_TRAILER_BYTES;

    var flags: u32 = 0;
    if (cfg.has_ple) flags |= rfrt_io.FLAG_Q4_HAS_PLE;
    if (cfg.has_mtp) flags |= rfrt_io.FLAG_Q4_HAS_MTP;
    if (cfg.has_vision) flags |= rfrt_io.FLAG_Q4_HAS_VISION;
    if (cfg.tie_word_embeddings) flags |= rfrt_io.FLAG_Q4_TIED_EMBEDDINGS;

    var hdr_raw: [rfrt_io.Q4_HEADER_BYTES]u8 = undefined;
    rfrt_io.encodeHeaderAndMeta(&cfg, flags, plan.items.len, data_offset, file_size, &hdr_raw);

    const table_raw = try allocator.alloc(u8, @intCast(table_bytes));
    defer allocator.free(table_raw);
    for (plan.items, 0..) |it, i| {
        const slot: *[rfrt_io.Q4_ENTRY_BYTES]u8 = @ptrCast(table_raw[i * rfrt_io.Q4_ENTRY_BYTES ..][0..rfrt_io.Q4_ENTRY_BYTES]);
        it.entry.encode(slot);
    }

    var hasher = Sha256.init(.{});
    hasher.update(&hdr_raw);
    hasher.update(table_raw);
    var digest: [rfrt_io.Q4_TRAILER_BYTES]u8 = undefined;
    hasher.final(&digest);

    // 4. Stream output `.rfrt` file with a single 64 MiB bounce buffer!
    var out_file = try dir.createFile(io, out_rfrt_path, .{ .truncate = true });
    defer out_file.close(io);

    try rfrt_io.writeExactAt(&out_file, io, 0, &hdr_raw);
    try rfrt_io.writeExactAt(&out_file, io, rfrt_io.Q4_HEADER_BYTES, table_raw);

    const scratch = try allocator.alloc(u8, STREAM_BUF_BYTES);
    defer allocator.free(scratch);

    for (plan.items) |it| {
        switch (it.src) {
            .direct => |loc| try idx.streamCopyTo(loc, &out_file, it.entry.data_offset, scratch),
            .owned_bytes => |bytes| try rfrt_io.writeExactAt(&out_file, io, it.entry.data_offset, bytes),
        }
    }
    try rfrt_io.writeExactAt(&out_file, io, trailer_offset, &digest);

    const elapsed_ns = t0.durationTo(Io.Clock.awake.now(io)).nanoseconds;
    return .{
        .total_tensors = plan.items.len,
        .gpu_tensors = gpu_count,
        .host_mmap_tensors = host_count,
        .gpu_bytes = gpu_bytes,
        .host_mmap_bytes = host_bytes,
        .file_size = file_size,
        .has_ple = cfg.has_ple,
        .has_mtp = cfg.has_mtp,
        .has_vision = cfg.has_vision,
        .mtp_norms_folded = mtp_fold_one,
        .elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0,
    };
}
