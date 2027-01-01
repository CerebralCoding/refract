const std = @import("std");
const build_options = @import("build_options");
const core = @import("../core/mod.zig");
const c = @import("c_abi.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const profiler_mod = @import("profiler.zig");

const MetalError = core.MetalError;
const Profiler = profiler_mod.Profiler;
const TimingSample = profiler_mod.TimingSample;

fn hashFileSha256(path: [:0]const u8) ?[32]u8 {
    const f = std.c.fopen(path.ptr, "rb") orelse return null;
    defer _ = std.c.fclose(f);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [16384]u8 = undefined;
    while (true) {
        const n = std.c.fread(&buf, 1, buf.len, f);
        if (n > 0) hasher.update(buf[0..n]);
        if (n < buf.len) break;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

fn envSlice(name: [:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name.ptr) orelse return null;
    return std.mem.span(raw);
}

pub const BufferBinding = struct {
    buffer: *const Buffer,
    offset: u64 = 0,
    index: u32,
};

pub const BytesBinding = extern struct {
    ptr: *const anyopaque,
    length: u64,
    index: u32,
    _pad: u32 = 0,

    pub fn fromValue(comptime T: type, value: *const T, index: u32) BytesBinding {
        return .{
            .ptr = @ptrCast(value),
            .length = @sizeOf(T),
            .index = index,
        };
    }
};

comptime {
    if (@sizeOf(BytesBinding) != @sizeOf(c.BytesBinding)) {
        @compileError("BytesBinding ABI size mismatch with c.BytesBinding");
    }
    if (@offsetOf(BytesBinding, "ptr") != @offsetOf(c.BytesBinding, "data") or
        @offsetOf(BytesBinding, "length") != @offsetOf(c.BytesBinding, "length") or
        @offsetOf(BytesBinding, "index") != @offsetOf(c.BytesBinding, "index"))
    {
        @compileError("BytesBinding ABI layout mismatch with c.BytesBinding");
    }
}

pub const Library = struct {
    device: *Device,
    handle: c.LibraryHandle,
    sha256: [32]u8 = @splat(0),
    has_sha256: bool = false,

    pub fn initFromData(device: *Device, data: []const u8) MetalError!Library {
        if (data.len == 0) return error.LibraryLoadFailed;
        var err_buf: [512]u8 = @splat(0);
        const handle = c.refract_metal_library_create_from_data(
            device.handle,
            data.ptr,
            data.len,
            &err_buf,
            err_buf.len,
        ) orelse return error.LibraryLoadFailed;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
        return .{
            .device = device,
            .handle = handle,
            .sha256 = digest,
            .has_sha256 = true,
        };
    }

    pub fn initFromFile(device: *Device, path: [:0]const u8) MetalError!Library {
        var err_buf: [512]u8 = @splat(0);
        const handle = c.refract_metal_library_create_from_file(
            device.handle,
            path.ptr,
            &err_buf,
            err_buf.len,
        ) orelse return error.LibraryLoadFailed;
        const maybe_digest = hashFileSha256(path);
        return .{
            .device = device,
            .handle = handle,
            .sha256 = maybe_digest orelse @splat(0),
            .has_sha256 = maybe_digest != null,
        };
    }

    pub fn deinit(self: *Library) void {
        if (self.handle == null) return;
        c.refract_metal_library_release(self.handle);
        self.handle = null;
    }

    pub fn createPipeline(self: *const Library, fn_name: [:0]const u8) MetalError!Pipeline {
        return Pipeline.init(self.device, self, fn_name);
    }

    pub fn createPipelineWithOptions(
        self: *const Library,
        fn_name: [:0]const u8,
        options: PipelineOptions,
    ) MetalError!Pipeline {
        return Pipeline.initWithOptions(self.device, self, fn_name, options);
    }
};

pub const Archive = struct {
    handle: c.ArchiveHandle,

    pub fn initFromFile(device: *Device, path: [:0]const u8) MetalError!Archive {
        var err_buf: [512]u8 = @splat(0);
        const handle = c.refract_metal_archive_load_from_file(
            device.handle,
            path.ptr,
            &err_buf,
            err_buf.len,
        ) orelse return error.LibraryLoadFailed;
        return .{ .handle = handle };
    }

    pub fn deinit(self: *Archive) void {
        if (self.handle == null) return;
        c.refract_metal_archive_release(self.handle);
        self.handle = null;
    }
};

pub const FnConstantU32 = c.FnConstantU32;

pub const PipelineOptions = struct {
    required_threads_per_threadgroup: ?[3]u64 = null,
    max_total_threads_per_threadgroup: u64 = 0,
    tg_size_multiple_of_simd: bool = false,
    specialize_fn_constants: bool = false,
    lookup_archive: ?*const Archive = null,
    fn_constants_u32: []const FnConstantU32 = &.{},

    pub fn toC(self: PipelineOptions) c.PipelineOptions {
        const req = self.required_threads_per_threadgroup orelse [3]u64{ 0, 0, 0 };
        return .{
            .required_tg_x = req[0],
            .required_tg_y = req[1],
            .required_tg_z = req[2],
            .max_total_threads_per_threadgroup = self.max_total_threads_per_threadgroup,
            .tg_size_multiple_of_simd = self.tg_size_multiple_of_simd,
            .specialize_fn_constants = self.specialize_fn_constants or self.fn_constants_u32.len > 0,
            .lookup_archive = if (self.lookup_archive) |a| a.handle else null,
            .fn_constants_u32 = if (self.fn_constants_u32.len > 0) self.fn_constants_u32.ptr else null,
            .fn_constant_u32_count = @intCast(self.fn_constants_u32.len),
        };
    }

    pub fn isDefault(self: PipelineOptions) bool {
        return self.required_threads_per_threadgroup == null and
            self.max_total_threads_per_threadgroup == 0 and
            !self.tg_size_multiple_of_simd and
            !self.specialize_fn_constants and
            self.lookup_archive == null and
            self.fn_constants_u32.len == 0;
    }
};

pub const Pipeline = struct {
    handle: c.PipelineHandle,
    max_total_threads_per_threadgroup: u64,
    thread_execution_width: u64,
    static_threadgroup_memory_length: u64,

    pub fn init(device: *Device, library: *const Library, fn_name: [:0]const u8) MetalError!Pipeline {
        return initWithOptions(device, library, fn_name, .{});
    }

    fn initWithCompilerAndOptions(
        device: *Device,
        library: *const Library,
        fn_name: [:0]const u8,
        options: PipelineOptions,
        capturing_compiler: c.CapturingCompilerHandle,
        override_lookup_archive: c.ArchiveHandle,
    ) MetalError!Pipeline {
        var err_buf: [512]u8 = @splat(0);
        var c_opts = options.toC();
        const use_override = override_lookup_archive != null and c_opts.lookup_archive == null;
        if (use_override) {
            c_opts.lookup_archive = override_lookup_archive;
        }
        const opts_ptr: ?*const c.PipelineOptions = if (options.isDefault() and !use_override) null else &c_opts;
        const handle = if (capturing_compiler != null)
            c.refract_metal_capturing_compiler_create_pipeline(
                capturing_compiler,
                library.handle,
                fn_name.ptr,
                opts_ptr,
                &err_buf,
                err_buf.len,
            )
        else
            c.refract_metal_pipeline_create_with_options(
                device.handle,
                library.handle,
                fn_name.ptr,
                opts_ptr,
                &err_buf,
                err_buf.len,
            );
        const resolved = handle orelse {
            const msg_len = std.mem.indexOfScalar(u8, &err_buf, 0) orelse err_buf.len;
            if (std.mem.indexOf(u8, err_buf[0..msg_len], "not found") != null) {
                return error.FunctionNotFound;
            }
            return error.PipelineCreationFailed;
        };
        errdefer c.refract_metal_pipeline_release(resolved);

        var info: c.PipelineInfo = undefined;
        if (!c.refract_metal_pipeline_query_info(resolved, &info)) {
            return error.PipelineCreationFailed;
        }

        return .{
            .handle = resolved,
            .max_total_threads_per_threadgroup = info.max_total_threads_per_threadgroup,
            .thread_execution_width = info.thread_execution_width,
            .static_threadgroup_memory_length = info.static_threadgroup_memory_length,
        };
    }

    pub fn initWithOptions(
        device: *Device,
        library: *const Library,
        fn_name: [:0]const u8,
        options: PipelineOptions,
    ) MetalError!Pipeline {
        return initWithCompilerAndOptions(device, library, fn_name, options, null, null);
    }

    pub fn deinit(self: *Pipeline) void {
        if (self.handle == null) return;
        c.refract_metal_pipeline_release(self.handle);
        self.handle = null;
    }

    pub const ParallelJob = struct {
        fn_name: [:0]const u8,
        dst_req: ?*Pipeline = null,
        dst_opt: ?*?Pipeline = null,
        enabled: bool = true,
        options: PipelineOptions = .{},
    };

    /// Resolves the persistent `MTL4Archive` cache path for a `(device, OS build, metal_std, library, jobs)` batch.
    /// Returns `null` when caching is disabled (`REFRACT_NO_PSO_CACHE=1`), `library` has no SHA-256,
    /// or no cache directory is configured.
    pub fn resolvePersistentCachePath(
        device: *const Device,
        library: *const Library,
        jobs: []const ParallelJob,
        out_buf: []u8,
    ) ?[:0]const u8 {
        if (!library.has_sha256 or jobs.len == 0) return null;
        if (envSlice("REFRACT_NO_PSO_CACHE")) |no_cache| {
            if (no_cache.len > 0 and !std.mem.eql(u8, no_cache, "0")) return null;
        }

        var dir_buf: [768]u8 = undefined;
        const cache_dir: []const u8 = if (envSlice("REFRACT_PSO_CACHE_DIR")) |explicit_dir| blk: {
            if (explicit_dir.len == 0) return null;
            break :blk std.mem.trimEnd(u8, explicit_dir, "/");
        } else if (envSlice("HOME")) |home_dir| blk: {
            if (home_dir.len == 0) return null;
            const trimmed = std.mem.trimEnd(u8, home_dir, "/");
            break :blk std.fmt.bufPrint(&dir_buf, "{s}/Library/Caches/refract/mtl4-pso", .{trimmed}) catch return null;
        } else return null;
        if (cache_dir.len == 0) return null;

        var os_build_buf: [64]u8 = @splat(0);
        const os_build_len = c.refract_metal_os_build_version(&os_build_buf, os_build_buf.len);
        const os_build = os_build_buf[0..os_build_len];

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update("refract-mtl4-pso-v1\x00");
        var reg_bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &reg_bytes, device.info.registry_id, .little);
        hasher.update(&reg_bytes);
        hasher.update(os_build);
        hasher.update("\x00");
        hasher.update(build_options.metal_std);
        hasher.update("\x00");
        hasher.update(&library.sha256);

        for (jobs) |job| {
            const en_b = [_]u8{@intFromBool(job.enabled)};
            hasher.update(&en_b);
            hasher.update(job.fn_name);
            hasher.update("\x00");
            const req = job.options.required_threads_per_threadgroup orelse [3]u64{ 0, 0, 0 };
            var opt_bytes: [33]u8 = undefined;
            std.mem.writeInt(u64, opt_bytes[0..8], req[0], .little);
            std.mem.writeInt(u64, opt_bytes[8..16], req[1], .little);
            std.mem.writeInt(u64, opt_bytes[16..24], req[2], .little);
            std.mem.writeInt(u64, opt_bytes[24..32], job.options.max_total_threads_per_threadgroup, .little);
            opt_bytes[32] = @intFromBool(job.options.tg_size_multiple_of_simd);
            hasher.update(&opt_bytes);
        }

        var key_digest: [32]u8 = undefined;
        hasher.final(&key_digest);
        const key_hex = std.fmt.bytesToHex(key_digest, .lower);

        if (out_buf.len < 2) return null;
        const formatted = std.fmt.bufPrint(out_buf[0 .. out_buf.len - 1], "{s}/pso-{s}.metallib", .{ cache_dir, &key_hex }) catch return null;
        out_buf[formatted.len] = 0;
        return out_buf[0..formatted.len :0];
    }

    /// Compiles a batch of Metal compute pipelines from `library` concurrently across up to 8
    /// threads, with automatic persistent `MTL4Archive` binary caching and graceful fallback.
    /// On failure of any required pipeline, every already-created pipeline is released.
    pub fn initManyParallel(
        device: *Device,
        library: *const Library,
        jobs: []const ParallelJob,
    ) MetalError!void {
        if (jobs.len == 0) return;

        // Initialize all optional outputs to null up front so cleanup is always well-defined.
        for (jobs) |job| {
            if (job.dst_opt) |opt_ptr| opt_ptr.* = null;
        }

        // Resolve automatic persistent MTL4Archive cache unless caller configured explicit archives.
        var any_job_archive = false;
        for (jobs) |job| {
            if (job.options.lookup_archive != null) {
                any_job_archive = true;
                break;
            }
        }
        var path_buf: [1024]u8 = undefined;
        const cache_path: ?[:0]const u8 = if (!any_job_archive and
            !c.refract_metal_device_has_explicit_archive_config(device.handle))
            resolvePersistentCachePath(device, library, jobs, &path_buf)
        else
            null;

        var loaded_archive: ?Archive = null;
        defer if (loaded_archive) |*a| a.deinit();
        var cap_compiler: c.CapturingCompilerHandle = null;
        defer if (cap_compiler != null) c.refract_metal_capturing_compiler_release(cap_compiler);

        if (cache_path) |cp| {
            if (Archive.initFromFile(device, cp)) |arch| {
                loaded_archive = arch;
            } else |_| {
                // Cache miss or corrupt/incompatible archive: compile with a fresh per-batch
                // capturing compiler and atomically replace the archive on success.
                cap_compiler = c.refract_metal_capturing_compiler_create(device.handle);
            }
        }
        const lookup_handle: c.ArchiveHandle = if (loaded_archive) |a| a.handle else null;

        const MAX_STACK_JOBS = 512;
        if (jobs.len > MAX_STACK_JOBS or jobs.len < 4) {
            var built: usize = 0;
            errdefer {
                var i: usize = built;
                while (i > 0) {
                    i -= 1;
                    const job = jobs[i];
                    if (job.dst_req) |p| p.deinit();
                    if (job.dst_opt) |opt_p| {
                        if (opt_p.*) |*p| p.deinit();
                        opt_p.* = null;
                    }
                }
            }
            for (jobs) |job| {
                if (job.dst_opt) |opt_p| {
                    opt_p.* = if (job.enabled)
                        Pipeline.initWithCompilerAndOptions(
                            device,
                            library,
                            job.fn_name,
                            job.options,
                            cap_compiler,
                            lookup_handle,
                        ) catch null
                    else
                        null;
                } else if (job.dst_req) |req_p| {
                    req_p.* = try Pipeline.initWithCompilerAndOptions(
                        device,
                        library,
                        job.fn_name,
                        job.options,
                        cap_compiler,
                        lookup_handle,
                    );
                }
                built += 1;
            }
            if (cap_compiler != null) {
                if (cache_path) |cp| {
                    _ = c.refract_metal_capturing_compiler_save_archive_atomic(cap_compiler, cp.ptr, null, 0);
                }
            }
            return;
        }

        var created: [MAX_STACK_JOBS]std.atomic.Value(bool) = undefined;
        for (0..jobs.len) |i| created[i] = std.atomic.Value(bool).init(false);

        const Ctx = struct {
            device: *Device,
            library: *const Library,
            jobs: []const ParallelJob,
            created: []std.atomic.Value(bool),
            cap_compiler: c.CapturingCompilerHandle,
            lookup_handle: c.ArchiveHandle,
            next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
            err_lock: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
            first_err: ?MetalError = null,

            fn worker(ctx: *@This()) void {
                while (true) {
                    if (ctx.failed.load(.acquire)) return;
                    const idx = ctx.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= ctx.jobs.len) return;
                    const job = ctx.jobs[idx];
                    if (job.dst_opt) |opt_p| {
                        if (job.enabled) {
                            if (Pipeline.initWithCompilerAndOptions(
                                ctx.device,
                                ctx.library,
                                job.fn_name,
                                job.options,
                                ctx.cap_compiler,
                                ctx.lookup_handle,
                            )) |p| {
                                opt_p.* = p;
                                ctx.created[idx].store(true, .release);
                            } else |_| {
                                opt_p.* = null;
                            }
                        } else {
                            opt_p.* = null;
                        }
                    } else if (job.dst_req) |req_p| {
                        const p = Pipeline.initWithCompilerAndOptions(
                            ctx.device,
                            ctx.library,
                            job.fn_name,
                            job.options,
                            ctx.cap_compiler,
                            ctx.lookup_handle,
                        ) catch |err| {
                            while (ctx.err_lock.swap(true, .acquire)) {}
                            if (ctx.first_err == null) ctx.first_err = err;
                            ctx.err_lock.store(false, .release);
                            ctx.failed.store(true, .release);
                            return;
                        };
                        req_p.* = p;
                        ctx.created[idx].store(true, .release);
                    }
                }
            }
        };

        var ctx = Ctx{
            .device = device,
            .library = library,
            .jobs = jobs,
            .created = created[0..jobs.len],
            .cap_compiler = cap_compiler,
            .lookup_handle = lookup_handle,
        };

        const n_threads: usize = @min(@as(usize, 8), jobs.len);
        var threads: [8]?std.Thread = @splat(null);
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, Ctx.worker, .{&ctx}) catch null;
        }
        Ctx.worker(&ctx);
        for (0..n_threads - 1) |ti| {
            if (threads[ti]) |t| t.join();
        }

        if (ctx.first_err) |err| {
            for (0..jobs.len) |i| {
                if (!created[i].load(.acquire)) continue;
                const job = jobs[i];
                if (job.dst_req) |p| p.deinit();
                if (job.dst_opt) |opt_p| {
                    if (opt_p.*) |*p| p.deinit();
                    opt_p.* = null;
                }
            }
            return err;
        }

        if (cap_compiler != null) {
            if (cache_path) |cp| {
                _ = c.refract_metal_capturing_compiler_save_archive_atomic(cap_compiler, cp.ptr, null, 0);
            }
        }
    }
};

pub const CommandQueue = struct {
    device: *Device,
    handle: c.QueueHandle,

    pub fn init(device: *Device) MetalError!CommandQueue {
        const handle = c.refract_metal_queue_create(device.handle) orelse
            return error.CommandQueueCreationFailed;
        return .{
            .device = device,
            .handle = handle,
        };
    }

    pub fn deinit(self: *CommandQueue) void {
        if (self.handle == null) return;
        c.refract_metal_queue_release(self.handle);
        self.handle = null;
    }

    pub fn beginCommandBuffer(self: *const CommandQueue) MetalError!CommandBuffer {
        return CommandBuffer.initOnQueue(self.device, self.handle);
    }
};

pub const ComputeEncoder = struct {
    pub const max_bindings: usize = 31;
    const fast_buf_cap: usize = 24;

    pub const IndirectGate = struct {
        buf: *const Buffer,
        slots: [][4]u32,
        next_slot: usize,
        end_slot: usize,
    };

    cmd: *CommandBuffer,
    handle: c.ComputeEncoderHandle,
    is_concurrent: bool = false,
    indirect_gate: ?IndirectGate = null,

    pub fn setIndirectGate(self: *ComputeEncoder, buf: *Buffer, start_slot: usize, max_slots: usize) MetalError!void {
        const raw = buf.asSliceMut(u32) catch return error.PrivateBufferNotCpuAccessible;
        const total_slots = raw.len / 4;
        if (start_slot + max_slots > total_slots) return error.InvalidBufferBinding;
        const slots_ptr: [*][4]u32 = @ptrCast(@alignCast(raw.ptr));
        self.indirect_gate = .{
            .buf = buf,
            .slots = slots_ptr[0..total_slots],
            .next_slot = start_slot,
            .end_slot = start_slot + max_slots,
        };
    }

    pub fn clearIndirectGate(self: *ComputeEncoder) void {
        self.indirect_gate = null;
    }

    inline fn validateThreadgroup(self: *const ComputeEncoder, pipeline: *const Pipeline, tg: [3]u64) MetalError!void {
        if (tg[0] == 0 or tg[1] == 0 or tg[2] == 0) return error.InvalidThreadgroupSize;
        if (tg[1] == 1 and tg[2] == 1) {
            if (tg[0] > pipeline.max_total_threads_per_threadgroup or
                tg[0] > self.cmd.device.info.max_threads_per_threadgroup[0])
            {
                return error.InvalidThreadgroupSize;
            }
            return;
        }
        const dev_max = self.cmd.device.info.max_threads_per_threadgroup;
        if (tg[0] > dev_max[0] or tg[1] > dev_max[1] or tg[2] > dev_max[2]) {
            return error.InvalidThreadgroupSize;
        }
        const xy = std.math.mul(u64, tg[0], tg[1]) catch return error.InvalidThreadgroupSize;
        const total = std.math.mul(u64, xy, tg[2]) catch return error.InvalidThreadgroupSize;
        if (total > pipeline.max_total_threads_per_threadgroup) {
            return error.InvalidThreadgroupSize;
        }
    }

    inline fn validateAndPackAddrs(
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
        out_addrs: []c.AddressBinding,
    ) MetalError!void {
        if (buffers.len > max_bindings or bytes_bindings.len > max_bindings) {
            return error.InvalidBufferBinding;
        }
        for (buffers, 0..) |b, i| {
            if (b.buffer.handle == null) return error.InvalidBufferBinding;
            if (b.offset >= b.buffer.logical_bytes) return error.InvalidBufferBinding;
            if (b.index >= max_bindings) return error.InvalidBufferBinding;
            out_addrs[i] = .{
                .gpu_address = b.buffer.gpu_address + b.offset,
                .index = b.index,
            };
        }
        for (bytes_bindings) |bb| {
            if (bb.length == 0 or bb.length > 4096) return error.InvalidBufferBinding;
            if (bb.index >= max_bindings) return error.InvalidBufferBinding;
        }
    }

    inline fn bytesBindingsPtr(bytes_bindings: []const BytesBinding) ?[*]const c.BytesBinding {
        return if (bytes_bindings.len > 0) @ptrCast(bytes_bindings.ptr) else null;
    }

    noinline fn dispatchThreadsLarge(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        var c_addrs: [max_bindings]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);
        c.refract_metal_compute_dispatch_threads_addr(
            self.handle,
            pipeline.handle,
            grid[0],
            grid[1],
            grid[2],
            tg[0],
            tg[1],
            tg[2],
            &c_addrs,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    noinline fn dispatchThreadgroupsLarge(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        tg_grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        var c_addrs: [max_bindings]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);
        c.refract_metal_compute_dispatch_threadgroups_addr(
            self.handle,
            pipeline.handle,
            tg_grid[0],
            tg_grid[1],
            tg_grid[2],
            tg[0],
            tg[1],
            tg[2],
            &c_addrs,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    noinline fn dispatchThreadgroupsIndirectLarge(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        indirect_gpu_addr: u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        var c_addrs: [max_bindings]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);
        c.refract_metal_compute_dispatch_threadgroups_indirect_addr(
            self.handle,
            pipeline.handle,
            indirect_gpu_addr,
            tg[0],
            tg[1],
            tg[2],
            &c_addrs,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    pub fn dispatchThreads(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return error.InvalidThreadgroupSize;
        try self.validateThreadgroup(pipeline, tg);

        if (self.indirect_gate) |*gate| {
            if (gate.next_slot >= gate.end_slot) return error.InvalidBufferBinding;
            const slot = gate.next_slot;
            gate.next_slot += 1;
            gate.slots[slot] = .{
                @intCast((grid[0] + tg[0] - 1) / tg[0]),
                @intCast((grid[1] + tg[1] - 1) / tg[1]),
                @intCast((grid[2] + tg[2] - 1) / tg[2]),
                0,
            };
            return self.dispatchThreadgroupsIndirect(
                pipeline,
                gate.buf,
                @as(u64, slot) * 16,
                tg,
                buffers,
                bytes_bindings,
            );
        }

        if (buffers.len > fast_buf_cap) {
            return self.dispatchThreadsLarge(pipeline, grid, tg, buffers, bytes_bindings);
        }
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);

        c.refract_metal_compute_dispatch_threads_addr(
            self.handle,
            pipeline.handle,
            grid[0],
            grid[1],
            grid[2],
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    pub fn dispatchThreadgroups(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        tg_grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        if (tg_grid[0] == 0 or tg_grid[1] == 0 or tg_grid[2] == 0) return error.InvalidThreadgroupSize;
        try self.validateThreadgroup(pipeline, tg);

        if (self.indirect_gate) |*gate| {
            if (gate.next_slot >= gate.end_slot) return error.InvalidBufferBinding;
            const slot = gate.next_slot;
            gate.next_slot += 1;
            gate.slots[slot] = .{
                @intCast(tg_grid[0]),
                @intCast(tg_grid[1]),
                @intCast(tg_grid[2]),
                0,
            };
            return self.dispatchThreadgroupsIndirect(
                pipeline,
                gate.buf,
                @as(u64, slot) * 16,
                tg,
                buffers,
                bytes_bindings,
            );
        }

        if (buffers.len > fast_buf_cap) {
            return self.dispatchThreadgroupsLarge(pipeline, tg_grid, tg, buffers, bytes_bindings);
        }
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);

        c.refract_metal_compute_dispatch_threadgroups_addr(
            self.handle,
            pipeline.handle,
            tg_grid[0],
            tg_grid[1],
            tg_grid[2],
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    /// Hot-path dispatch for trusted internal callers: skips per-dispatch bounds and threadgroup
    /// validation in ReleaseFast while preserving assertions in Debug/ReleaseSafe.
    pub inline fn dispatchThreadsFast(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) void {
        std.debug.assert(grid[0] > 0 and grid[1] > 0 and grid[2] > 0);
        std.debug.assert(tg[0] > 0 and tg[1] > 0 and tg[2] > 0);
        std.debug.assert(self.indirect_gate == null);
        std.debug.assert(buffers.len <= fast_buf_cap);
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        for (buffers, 0..) |b, i| {
            std.debug.assert(b.buffer.handle != null);
            std.debug.assert(b.offset < b.buffer.logical_bytes);
            std.debug.assert(b.index < max_bindings);
            c_addrs[i] = .{
                .gpu_address = b.buffer.gpu_address + b.offset,
                .index = b.index,
            };
        }
        c.refract_metal_compute_dispatch_threads_addr(
            self.handle,
            pipeline.handle,
            grid[0],
            grid[1],
            grid[2],
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    /// Hot-path threadgroup dispatch for trusted internal callers: skips per-dispatch bounds and
    /// threadgroup validation in ReleaseFast while preserving assertions in Debug/ReleaseSafe.
    pub inline fn dispatchThreadgroupsFast(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        tg_grid: [3]u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) void {
        std.debug.assert(tg_grid[0] > 0 and tg_grid[1] > 0 and tg_grid[2] > 0);
        std.debug.assert(tg[0] > 0 and tg[1] > 0 and tg[2] > 0);
        std.debug.assert(self.indirect_gate == null);
        std.debug.assert(buffers.len <= fast_buf_cap);
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        for (buffers, 0..) |b, i| {
            std.debug.assert(b.buffer.handle != null);
            std.debug.assert(b.offset < b.buffer.logical_bytes);
            std.debug.assert(b.index < max_bindings);
            c_addrs[i] = .{
                .gpu_address = b.buffer.gpu_address + b.offset,
                .index = b.index,
            };
        }
        c.refract_metal_compute_dispatch_threadgroups_addr(
            self.handle,
            pipeline.handle,
            tg_grid[0],
            tg_grid[1],
            tg_grid[2],
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    pub fn dispatchThreadgroupsIndirect(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        indirect_buf: *const Buffer,
        indirect_offset: u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) MetalError!void {
        try self.validateThreadgroup(pipeline, tg);
        const indirect_gpu_addr = indirect_buf.gpu_address + indirect_offset;

        if (buffers.len > fast_buf_cap) {
            return self.dispatchThreadgroupsIndirectLarge(pipeline, indirect_gpu_addr, tg, buffers, bytes_bindings);
        }
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        try validateAndPackAddrs(buffers, bytes_bindings, &c_addrs);

        c.refract_metal_compute_dispatch_threadgroups_indirect_addr(
            self.handle,
            pipeline.handle,
            indirect_gpu_addr,
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    /// Hot-path indirect threadgroup dispatch for trusted internal callers.
    pub inline fn dispatchThreadgroupsIndirectFast(
        self: *ComputeEncoder,
        pipeline: *const Pipeline,
        indirect_buf: *const Buffer,
        indirect_offset: u64,
        tg: [3]u64,
        buffers: []const BufferBinding,
        bytes_bindings: []const BytesBinding,
    ) void {
        std.debug.assert(tg[0] > 0 and tg[1] > 0 and tg[2] > 0);
        std.debug.assert(buffers.len <= fast_buf_cap);
        var c_addrs: [fast_buf_cap]c.AddressBinding = undefined;
        for (buffers, 0..) |b, i| {
            std.debug.assert(b.buffer.handle != null);
            std.debug.assert(b.offset < b.buffer.logical_bytes);
            std.debug.assert(b.index < max_bindings);
            c_addrs[i] = .{
                .gpu_address = b.buffer.gpu_address + b.offset,
                .index = b.index,
            };
        }
        c.refract_metal_compute_dispatch_threadgroups_indirect_addr(
            self.handle,
            pipeline.handle,
            indirect_buf.gpu_address + indirect_offset,
            tg[0],
            tg[1],
            tg[2],
            if (buffers.len > 0) &c_addrs else null,
            buffers.len,
            bytesBindingsPtr(bytes_bindings),
            bytes_bindings.len,
        );
        self.cmd.dispatch_count += 1;
    }

    /// Inserts a buffer-scope memory barrier (`MTL4VisibilityOptionDevice`) when encoding into a
    /// concurrent compute encoder. No-op for standard serial compute encoders.
    pub fn memoryBarrier(self: *ComputeEncoder) void {
        if (!self.is_concurrent or self.handle == null) return;
        c.refract_metal_compute_memory_barrier(self.handle);
    }

    /// Inserts an execution-only barrier (`MTL4VisibilityOptionNone`, no cache flush) when encoding
    /// into a concurrent compute encoder — suitable for WAR hazards where subsequent dispatches
    /// overwrite previously read buffers. No-op for standard serial compute encoders.
    pub fn executionBarrier(self: *ComputeEncoder) void {
        if (!self.is_concurrent or self.handle == null) return;
        c.refract_metal_compute_execution_barrier(self.handle);
    }

    /// Inserts a combined compute+blit visibility barrier (`MTLStageDispatch | MTLStageBlit`).
    pub fn blitBarrier(self: *ComputeEncoder) void {
        if (self.handle == null) return;
        c.refract_metal_compute_blit_barrier(self.handle);
    }

    /// Encodes a GPU-to-GPU buffer copy directly inside this Metal 4 compute encoder.
    pub fn copyBuffer(
        self: *ComputeEncoder,
        src: *const Buffer,
        src_offset: u64,
        dst: *const Buffer,
        dst_offset: u64,
        size: u64,
    ) void {
        std.debug.assert(self.handle != null and size > 0);
        std.debug.assert(src_offset + size <= src.logical_bytes);
        std.debug.assert(dst_offset + size <= dst.logical_bytes);
        _ = c.refract_metal_compute_copy_buffer(self.handle, src.handle, src_offset, dst.handle, dst_offset, size);
    }

    /// Encodes a GPU byte fill directly inside this Metal 4 compute encoder.
    pub fn fillBuffer(
        self: *ComputeEncoder,
        dst: *const Buffer,
        dst_offset: u64,
        size: u64,
        value: u8,
    ) void {
        std.debug.assert(self.handle != null and size > 0);
        std.debug.assert(dst_offset + size <= dst.logical_bytes);
        _ = c.refract_metal_compute_fill_buffer(self.handle, dst.handle, dst_offset, size, value);
    }

    pub fn end(self: *ComputeEncoder) void {
        if (self.handle == null) return;
        c.refract_metal_compute_end(self.handle);
        self.handle = null;
    }
};

pub const BlitEncoder = struct {
    cmd: *CommandBuffer,
    handle: c.BlitEncoderHandle,

    pub fn copy(
        self: *BlitEncoder,
        src: *const Buffer,
        src_offset: u64,
        dst: *const Buffer,
        dst_offset: u64,
        size: u64,
    ) MetalError!void {
        if (self.handle == null) return error.CommandEncoderCreationFailed;
        if (size == 0) return error.InvalidTransferRange;
        if (src.handle == null or dst.handle == null) return error.InvalidBufferBinding;
        const src_end = std.math.add(u64, src_offset, size) catch return error.InvalidTransferRange;
        const dst_end = std.math.add(u64, dst_offset, size) catch return error.InvalidTransferRange;
        if (src_end > src.logical_bytes or dst_end > dst.logical_bytes) {
            return error.InvalidTransferRange;
        }
        if (!c.refract_metal_blit_copy(self.handle, src.handle, src_offset, dst.handle, dst_offset, size)) {
            return error.CommandEncoderCreationFailed;
        }
    }

    pub fn end(self: *BlitEncoder) void {
        if (self.handle == null) return;
        c.refract_metal_blit_end(self.handle);
        self.handle = null;
    }
};

pub const CommandBuffer = struct {
    device: *Device,
    handle: c.CommandBufferHandle,
    created_ns: u64,
    submit_ns: u64 = 0,
    dispatch_count: u32,
    committed: bool,
    is_reusable: bool = false,

    pub fn init(device: *Device) MetalError!CommandBuffer {
        return initOnQueue(device, device.queue);
    }

    pub fn initReusable(device: *Device) MetalError!CommandBuffer {
        const handle = c.refract_metal_cmd_create_reusable(device.queue) orelse
            return error.CommandBufferCreationFailed;
        return .{
            .device = device,
            .handle = handle,
            .created_ns = 0,
            .submit_ns = 0,
            .dispatch_count = 0,
            .committed = false,
            .is_reusable = true,
        };
    }

    pub fn initOnQueue(device: *Device, queue: c.QueueHandle) MetalError!CommandBuffer {
        const start_ns = profiler_mod.hostTimeNs();
        const handle = c.refract_metal_cmd_create(queue) orelse
            return error.CommandBufferCreationFailed;
        return .{
            .device = device,
            .handle = handle,
            .created_ns = start_ns,
            .submit_ns = 0,
            .dispatch_count = 0,
            .committed = false,
        };
    }

    pub fn initProfiled(device: *Device) MetalError!CommandBuffer {
        return initOnQueue(device, device.queue);
    }

    pub fn deinit(self: *CommandBuffer) void {
        if (self.handle == null) return;
        if (self.is_reusable) {
            c.refract_metal_cmd_destroy_reusable(self.handle);
        } else {
            c.refract_metal_cmd_release(self.handle);
        }
        self.handle = null;
    }

    pub fn beginComputeEncoder(self: *CommandBuffer) MetalError!ComputeEncoder {
        const enc = c.refract_metal_cmd_begin_compute(self.handle) orelse
            return error.CommandEncoderCreationFailed;
        return .{
            .cmd = self,
            .handle = enc,
            .is_concurrent = false,
        };
    }

    pub fn beginComputeEncoderConcurrent(self: *CommandBuffer) MetalError!ComputeEncoder {
        const enc = c.refract_metal_cmd_begin_compute_concurrent(self.handle) orelse
            return error.CommandEncoderCreationFailed;
        return .{
            .cmd = self,
            .handle = enc,
            .is_concurrent = true,
        };
    }

    pub fn beginBlitEncoder(self: *CommandBuffer) MetalError!BlitEncoder {
        const enc = c.refract_metal_cmd_begin_blit(self.handle) orelse
            return error.CommandEncoderCreationFailed;
        return .{
            .cmd = self,
            .handle = enc,
        };
    }

    pub fn encodeBlitCopy(
        self: *CommandBuffer,
        src: *const Buffer,
        src_offset: u64,
        dst: *const Buffer,
        dst_offset: u64,
        size: u64,
    ) MetalError!void {
        if (size == 0) return error.InvalidTransferRange;
        const src_end = std.math.add(u64, src_offset, size) catch return error.InvalidTransferRange;
        const dst_end = std.math.add(u64, dst_offset, size) catch return error.InvalidTransferRange;
        if (src_end > src.logical_bytes or dst_end > dst.logical_bytes) {
            return error.InvalidTransferRange;
        }
        if (!c.refract_metal_cmd_encode_blit_copy(self.handle, src.handle, src_offset, dst.handle, dst_offset, size)) {
            return error.CommandEncoderCreationFailed;
        }
    }

    /// Commits this command buffer asynchronously without blocking the host CPU.
    pub fn commit(self: *CommandBuffer) MetalError!void {
        self.submit_ns = profiler_mod.hostTimeNs();
        if (!c.refract_metal_cmd_commit(self.handle)) {
            return error.CommandExecutionFailed;
        }
        self.committed = true;
    }

    /// Commits this command buffer asynchronously with Metal 4 GPU feedback timing enabled.
    pub fn commitWithTiming(self: *CommandBuffer) MetalError!void {
        self.submit_ns = profiler_mod.hostTimeNs();
        if (!c.refract_metal_cmd_commit_with_timing(self.handle)) {
            return error.CommandExecutionFailed;
        }
        self.committed = true;
    }

    /// Waits for a previously `commit()`-ed command buffer to finish and records timing.
    pub fn wait(
        self: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        const encode_ns = self.submit_ns -| self.created_ns;
        const want_timing = if (profiler) |p| p.enabled else false;

        var timing: c.CommandTiming = undefined;
        const ok = c.refract_metal_cmd_wait(
            self.handle,
            if (want_timing) &timing else null,
            null,
            0,
        );
        const complete_ns = profiler_mod.hostTimeNs();

        if (!ok) {
            return error.CommandExecutionFailed;
        }

        const gpu_ns, const gpu_valid, const sched_ns = if (want_timing) blk: {
            const gpu = profiler_mod.secondsDeltaToNs(timing.gpu_start_s, timing.gpu_end_s);
            const sched = profiler_mod.secondsDeltaToNs(timing.kernel_start_s, timing.kernel_end_s);
            break :blk .{ gpu.ns, gpu.valid, sched.ns };
        } else .{ @as(u64, 0), false, @as(u64, 0) };

        const sample = TimingSample{
            .label = label,
            .host_encode_ns = encode_ns,
            .host_submit_to_complete_ns = complete_ns -| self.submit_ns,
            .kernel_schedule_duration_ns = sched_ns,
            .gpu_duration_ns = gpu_ns,
            .dispatch_count = self.dispatch_count,
            .gpu_timestamps_valid = gpu_valid,
        };
        if (profiler) |p| {
            p.record(sample);
        }
        return sample;
    }

    pub fn commitAndWait(
        self: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        const want_timing = if (profiler) |p| p.enabled else false;
        self.submit_ns = profiler_mod.hostTimeNs();
        const encode_ns = self.submit_ns -| self.created_ns;

        var timing: c.CommandTiming = undefined;
        const ok = c.refract_metal_cmd_commit_and_wait(
            self.handle,
            if (want_timing) &timing else null,
            null,
            0,
        );
        const complete_ns = profiler_mod.hostTimeNs();
        self.committed = true;

        if (!ok) {
            return error.CommandExecutionFailed;
        }

        const gpu_ns, const gpu_valid, const sched_ns = if (want_timing) blk: {
            const gpu = profiler_mod.secondsDeltaToNs(timing.gpu_start_s, timing.gpu_end_s);
            const sched = profiler_mod.secondsDeltaToNs(timing.kernel_start_s, timing.kernel_end_s);
            break :blk .{ gpu.ns, gpu.valid, sched.ns };
        } else .{ @as(u64, 0), false, @as(u64, 0) };

        const sample = TimingSample{
            .label = label,
            .host_encode_ns = encode_ns,
            .host_submit_to_complete_ns = complete_ns -| self.submit_ns,
            .kernel_schedule_duration_ns = sched_ns,
            .gpu_duration_ns = gpu_ns,
            .dispatch_count = self.dispatch_count,
            .gpu_timestamps_valid = gpu_valid,
        };
        if (profiler) |p| {
            p.record(sample);
        }
        return sample;
    }

    /// Re-commits a recorded reusable Metal 4 command buffer without re-encoding from Zig.
    pub fn replayAndWait(
        self: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        std.debug.assert(self.is_reusable);
        const want_timing = if (profiler) |p| p.enabled else false;
        self.submit_ns = profiler_mod.hostTimeNs();

        var timing: c.CommandTiming = undefined;
        const ok = c.refract_metal_cmd_replay_and_wait(
            self.handle,
            if (want_timing) &timing else null,
            null,
            0,
        );
        const complete_ns = profiler_mod.hostTimeNs();
        self.committed = true;

        if (!ok) {
            return error.CommandExecutionFailed;
        }

        const gpu_ns, const gpu_valid, const sched_ns = if (want_timing) blk: {
            const gpu = profiler_mod.secondsDeltaToNs(timing.gpu_start_s, timing.gpu_end_s);
            const sched = profiler_mod.secondsDeltaToNs(timing.kernel_start_s, timing.kernel_end_s);
            break :blk .{ gpu.ns, gpu.valid, sched.ns };
        } else .{ @as(u64, 0), false, @as(u64, 0) };

        const sample = TimingSample{
            .label = label,
            .host_encode_ns = 0,
            .host_submit_to_complete_ns = complete_ns -| self.submit_ns,
            .kernel_schedule_duration_ns = sched_ns,
            .gpu_duration_ns = gpu_ns,
            .dispatch_count = self.dispatch_count,
            .gpu_timestamps_valid = gpu_valid,
        };
        if (profiler) |p| {
            p.record(sample);
        }
        return sample;
    }
};
