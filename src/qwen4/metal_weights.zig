const std = @import("std");
const Io = std.Io;
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const config_mod = @import("config.zig");
const rfrt_io = @import("rfrt_io.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const MetalError = core.MetalError;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4HostWeights = config_mod.Qwen4HostWeights;
const AffineG64HostMatrix = config_mod.AffineG64HostMatrix;
const Q4RfrtFile = rfrt_io.Q4RfrtFile;
const Qwen4EngramMmap = rfrt_io.Qwen4EngramMmap;
const AFFINE_GROUP_SIZE = config_mod.AFFINE_GROUP_SIZE;

pub const MetalAffineG64Weight = struct {
    rows: usize,
    cols: usize,
    weight: Buffer, // [rows, cols] u8
    scales: Buffer, // [rows, cols/64] bf16
    biases: Buffer, // [rows, cols/64] bf16

    pub fn deinit(self: *MetalAffineG64Weight) void {
        self.biases.deinit();
        self.scales.deinit();
        self.weight.deinit();
    }

    pub fn gpuBytes(self: *const MetalAffineG64Weight) u64 {
        return self.weight.logical_bytes + self.scales.logical_bytes + self.biases.logical_bytes;
    }

    pub fn uploadFromHost(device: *Device, mat: *const AffineG64HostMatrix) MetalError!MetalAffineG64Weight {
        var w = try allocSharedCopy(device, mat.weight);
        errdefer w.deinit();
        var s = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.scales));
        errdefer s.deinit();
        const b = try allocSharedCopy(device, std.mem.sliceAsBytes(mat.biases));
        return .{ .rows = mat.rows, .cols = mat.cols, .weight = w, .scales = s, .biases = b };
    }
};

pub const MetalHcWeights = struct {
    hc_norm: Buffer, // [hc_dim] bf16
    down: MetalAffineG64Weight,
    up: MetalAffineG64Weight,
    use_combine: bool,

    pub fn deinit(self: *MetalHcWeights) void {
        self.up.deinit();
        self.down.deinit();
        self.hc_norm.deinit();
    }

    pub fn gpuBytes(self: *const MetalHcWeights) u64 {
        return self.hc_norm.logical_bytes + self.down.gpuBytes() + self.up.gpuBytes();
    }
};

pub const MetalGdnWeights = struct {
    in_proj_qkv: MetalAffineG64Weight,
    in_proj_z: MetalAffineG64Weight,
    in_proj_b: MetalAffineG64Weight,
    in_proj_a: MetalAffineG64Weight,
    conv1d_weight: Buffer, // [conv_dim, K] f32 (converted once at load for qwen38_gdn kernels)
    dt_bias: Buffer, // [n_v] f32
    a_log: Buffer, // [n_v] f32
    norm_weight: Buffer, // [dv] bf16
    out_proj: MetalAffineG64Weight,

    pub fn deinit(self: *MetalGdnWeights) void {
        self.out_proj.deinit();
        self.norm_weight.deinit();
        self.a_log.deinit();
        self.dt_bias.deinit();
        self.conv1d_weight.deinit();
        self.in_proj_a.deinit();
        self.in_proj_b.deinit();
        self.in_proj_z.deinit();
        self.in_proj_qkv.deinit();
    }

    pub fn gpuBytes(self: *const MetalGdnWeights) u64 {
        return self.in_proj_qkv.gpuBytes() + self.in_proj_z.gpuBytes() + self.in_proj_b.gpuBytes() +
            self.in_proj_a.gpuBytes() + self.conv1d_weight.logical_bytes + self.dt_bias.logical_bytes +
            self.a_log.logical_bytes + self.norm_weight.logical_bytes + self.out_proj.gpuBytes();
    }
};

pub const MetalQsaWeights = struct {
    q_proj: MetalAffineG64Weight,
    k_proj: MetalAffineG64Weight,
    v_proj: MetalAffineG64Weight,
    o_proj: MetalAffineG64Weight,
    q_norm: Buffer, // [hd] bf16
    k_norm: Buffer, // [hd] bf16
    indexer_qk_proj: MetalAffineG64Weight,
    indexer_q_norm: Buffer, // [idx_hd] bf16
    indexer_k_norm: Buffer, // [idx_hd] bf16

    pub fn deinit(self: *MetalQsaWeights) void {
        self.indexer_k_norm.deinit();
        self.indexer_q_norm.deinit();
        self.indexer_qk_proj.deinit();
        self.k_norm.deinit();
        self.q_norm.deinit();
        self.o_proj.deinit();
        self.v_proj.deinit();
        self.k_proj.deinit();
        self.q_proj.deinit();
    }

    pub fn gpuBytes(self: *const MetalQsaWeights) u64 {
        return self.q_proj.gpuBytes() + self.k_proj.gpuBytes() + self.v_proj.gpuBytes() +
            self.o_proj.gpuBytes() + self.q_norm.logical_bytes + self.k_norm.logical_bytes +
            self.indexer_qk_proj.gpuBytes() + self.indexer_q_norm.logical_bytes + self.indexer_k_norm.logical_bytes;
    }
};

pub const MetalMoeWeights = struct {
    router_gate: Buffer, // [num_experts, D] bf16
    experts_gate: MetalAffineG64Weight,
    experts_up: MetalAffineG64Weight,
    experts_down: MetalAffineG64Weight,
    shared_gate: MetalAffineG64Weight,
    shared_up: MetalAffineG64Weight,
    shared_down: MetalAffineG64Weight,
    shared_expert_gate: Buffer, // [D] bf16

    pub fn deinit(self: *MetalMoeWeights) void {
        self.shared_expert_gate.deinit();
        self.shared_down.deinit();
        self.shared_up.deinit();
        self.shared_gate.deinit();
        self.experts_down.deinit();
        self.experts_up.deinit();
        self.experts_gate.deinit();
        self.router_gate.deinit();
    }

    pub fn gpuBytes(self: *const MetalMoeWeights) u64 {
        return self.router_gate.logical_bytes + self.experts_gate.gpuBytes() + self.experts_up.gpuBytes() +
            self.experts_down.gpuBytes() + self.shared_gate.gpuBytes() + self.shared_up.gpuBytes() +
            self.shared_down.gpuBytes() + self.shared_expert_gate.logical_bytes;
    }
};

pub const MetalPleWeights = struct {
    key_proj: MetalAffineG64Weight,
    value_proj: MetalAffineG64Weight,
    norm_key: Buffer, // [hc_dim] bf16
    norm_query: Buffer, // [hc_dim] bf16
    norm_conv: Buffer, // [hc_dim] bf16
    conv1d_weight: Buffer, // [hc_dim, ple_conv_kernel_size] bf16

    pub fn deinit(self: *MetalPleWeights) void {
        self.conv1d_weight.deinit();
        self.norm_conv.deinit();
        self.norm_query.deinit();
        self.norm_key.deinit();
        self.value_proj.deinit();
        self.key_proj.deinit();
    }

    pub fn gpuBytes(self: *const MetalPleWeights) u64 {
        return self.key_proj.gpuBytes() + self.value_proj.gpuBytes() + self.norm_key.logical_bytes +
            self.norm_query.logical_bytes + self.norm_conv.logical_bytes + self.conv1d_weight.logical_bytes;
    }
};

pub const MetalLayerAttnWeights = union(config_mod.LayerType) {
    linear_attention: MetalGdnWeights,
    full_attention: MetalQsaWeights,

    pub fn deinit(self: *MetalLayerAttnWeights) void {
        switch (self.*) {
            .linear_attention => |*g| g.deinit(),
            .full_attention => |*a| a.deinit(),
        }
    }

    pub fn gpuBytes(self: *const MetalLayerAttnWeights) u64 {
        return switch (self.*) {
            .linear_attention => |*g| g.gpuBytes(),
            .full_attention => |*a| a.gpuBytes(),
        };
    }
};

pub const MetalLayerWeights = struct {
    attn_hc: MetalHcWeights,
    attn: MetalLayerAttnWeights,
    mlp_hc: MetalHcWeights,
    moe: MetalMoeWeights,

    pub fn deinit(self: *MetalLayerWeights) void {
        self.moe.deinit();
        self.mlp_hc.deinit();
        self.attn.deinit();
        self.attn_hc.deinit();
    }

    pub fn gpuBytes(self: *const MetalLayerWeights) u64 {
        return self.attn_hc.gpuBytes() + self.attn.gpuBytes() + self.mlp_hc.gpuBytes() + self.moe.gpuBytes();
    }
};

pub const MetalMtpWeights = struct {
    pre_fc_norm_embedding: Buffer, // [D] bf16
    pre_fc_norm_hidden: Buffer, // [hc_dim] bf16
    fc_embedding: MetalAffineG64Weight,
    fc_hidden: MetalAffineG64Weight,
    layer: MetalLayerWeights,
    hc_mixer: MetalHcWeights,

    pub fn deinit(self: *MetalMtpWeights) void {
        self.hc_mixer.deinit();
        self.layer.deinit();
        self.fc_hidden.deinit();
        self.fc_embedding.deinit();
        self.pre_fc_norm_hidden.deinit();
        self.pre_fc_norm_embedding.deinit();
    }

    pub fn gpuBytes(self: *const MetalMtpWeights) u64 {
        return self.pre_fc_norm_embedding.logical_bytes + self.pre_fc_norm_hidden.logical_bytes +
            self.fc_embedding.gpuBytes() + self.fc_hidden.gpuBytes() + self.layer.gpuBytes() + self.hc_mixer.gpuBytes();
    }
};

pub const Qwen4MetalWeights = struct {
    allocator: std.mem.Allocator,
    config: Qwen4Config,
    embed_tokens: MetalAffineG64Weight,
    layers: []MetalLayerWeights,
    ple: ?MetalPleWeights = null,
    hc_mixer: MetalHcWeights,
    lm_head: ?MetalAffineG64Weight = null,
    mtp: ?MetalMtpWeights = null,

    // Engram lookup source: either zero-VRAM mmap of `.rfrt` Zone 1 OR host pointer for synthetic tests.
    engram_mmap: ?Qwen4EngramMmap = null,
    engram_rfrt: ?Q4RfrtFile = null,
    engram_host_tables: ?[]const AffineG64HostMatrix = null,
    engram_hash_spec: ?config_mod.EngramHashSpec = null,

    pub fn deinit(self: *Qwen4MetalWeights) void {
        if (self.engram_mmap) |*m| m.deinit();
        if (self.engram_rfrt) |*f| f.deinit();
        if (self.mtp) |*m| m.deinit();
        if (self.lm_head) |*lm| lm.deinit();
        self.hc_mixer.deinit();
        if (self.ple) |*p| p.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.embed_tokens.deinit();
        self.config.deinit();
    }

    pub fn gpuBytes(self: *const Qwen4MetalWeights) u64 {
        var total: u64 = self.embed_tokens.gpuBytes() + self.hc_mixer.gpuBytes();
        for (self.layers) |*l| total += l.gpuBytes();
        if (self.ple) |*p| total += p.gpuBytes();
        if (self.lm_head) |*lm| total += lm.gpuBytes();
        if (self.mtp) |*m| total += m.gpuBytes();
        return total;
    }

    /// Looks up Engram N-gram embeddings for `tokens` into `out_f32` (`[tokens.len * ple_embed_dim]`),
    /// advancing `prev_tokens` in place (works for both mmap `.rfrt` and synthetic host tables!).
    pub fn lookupEngramBatch(
        self: *const Qwen4MetalWeights,
        tokens: []const u32,
        prev_tokens: []u32,
        out_f32: []f32,
    ) void {
        if (self.engram_mmap) |*mm| {
            mm.lookupBatch(tokens, prev_tokens, out_f32);
            return;
        }
        if (self.engram_host_tables) |tables| {
            const spec = self.engram_hash_spec.?;
            const n_heads = spec.ngram_heads;
            const hdim = self.config.ngramHeadDim();
            const ple_dim = n_heads * hdim;
            const hist_len = spec.ngram_size - 1;
            var rows: [config_mod.MAX_NGRAM_HEADS]u64 = @splat(0);
            for (tokens, 0..) |tok, ti| {
                spec.hashStep(tok, prev_tokens, rows[0..n_heads]);
                for (0..hist_len - 1) |i| prev_tokens[i] = prev_tokens[i + 1];
                prev_tokens[hist_len - 1] = tok;
                const dst_tok = out_f32[ti * ple_dim ..][0..ple_dim];
                for (0..n_heads) |h| {
                    tables[h].dequantizeRow(@intCast(rows[h]), dst_tok[h * hdim ..][0..hdim]);
                }
            }
        }
    }

    /// Uploads synthetic `Qwen4HostWeights` directly to Metal unified memory (used by parity tests).
    pub fn uploadFromHost(allocator: std.mem.Allocator, device: *Device, host: *const Qwen4HostWeights) !Qwen4MetalWeights {
        var cfg = try host.config.clone(allocator);
        errdefer cfg.deinit();

        var embed = try MetalAffineG64Weight.uploadFromHost(device, &host.embed_tokens);
        errdefer embed.deinit();

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit();
            allocator.free(layers);
        }
        for (host.layers, 0..) |*hl, li| {
            layers[li] = try uploadLayerFromHost(device, hl);
            built += 1;
        }

        var ple: ?MetalPleWeights = null;
        errdefer if (ple) |*p| p.deinit();
        if (host.ple) |*hp| {
            var kp = try MetalAffineG64Weight.uploadFromHost(device, &hp.key_proj);
            errdefer kp.deinit();
            var vp = try MetalAffineG64Weight.uploadFromHost(device, &hp.value_proj);
            errdefer vp.deinit();
            var nk = try allocSharedBf16FromF32(device, hp.norm_key);
            errdefer nk.deinit();
            var nq = try allocSharedBf16FromF32(device, hp.norm_query);
            errdefer nq.deinit();
            var nc = try allocSharedBf16FromF32(device, hp.norm_conv);
            errdefer nc.deinit();
            const cw = try allocSharedBf16FromF32(device, hp.conv1d_weight);
            ple = .{
                .key_proj = kp,
                .value_proj = vp,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .conv1d_weight = cw,
            };
        }

        var hc_mixer = try uploadHcFromHost(device, &host.hc_mixer);
        errdefer hc_mixer.deinit();

        var lm_head: ?MetalAffineG64Weight = null;
        errdefer if (lm_head) |*lm| lm.deinit();
        if (host.lm_head) |*hlm| {
            lm_head = try MetalAffineG64Weight.uploadFromHost(device, hlm);
        }

        var mtp: ?MetalMtpWeights = null;
        errdefer if (mtp) |*m| m.deinit();
        if (host.mtp) |*hm| {
            var pne = try allocSharedBf16FromF32(device, hm.pre_fc_norm_embedding);
            errdefer pne.deinit();
            var pnh = try allocSharedBf16FromF32(device, hm.pre_fc_norm_hidden);
            errdefer pnh.deinit();
            var fe = try MetalAffineG64Weight.uploadFromHost(device, &hm.fc_embedding);
            errdefer fe.deinit();
            var fh = try MetalAffineG64Weight.uploadFromHost(device, &hm.fc_hidden);
            errdefer fh.deinit();
            var ml = try uploadLayerFromHost(device, &hm.layer);
            errdefer ml.deinit();
            const mm = try uploadHcFromHost(device, &hm.hc_mixer);
            mtp = .{
                .pre_fc_norm_embedding = pne,
                .pre_fc_norm_hidden = pnh,
                .fc_embedding = fe,
                .fc_hidden = fh,
                .layer = ml,
                .hc_mixer = mm,
            };
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .layers = layers,
            .ple = ple,
            .hc_mixer = hc_mixer,
            .lm_head = lm_head,
            .mtp = mtp,
            .engram_host_tables = if (host.ple) |*hp| hp.tables else null,
            .engram_hash_spec = if (cfg.has_ple) config_mod.EngramHashSpec.init(&cfg, 0) else null,
        };
    }

    /// Loads a `qwen4-moe` `.rfrt` checkpoint directly into Metal unified memory using parallel
    /// `pread` workers for Zone 0 (GPU weights) and zero-copy `mmap` for Zone 1 (CPU Engram tables).
    pub fn loadFromRfrt(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
    ) !Qwen4MetalWeights {
        var rfrt = try Q4RfrtFile.open(allocator, dir, io, rfrt_path);
        errdefer rfrt.deinit();

        var cfg = try rfrt.header.config.clone(allocator);
        errdefer cfg.deinit();

        // Collect all GPU read jobs so we allocate buffers first, then fill all ~36 GB in parallel!
        const ReadJob = struct {
            file_offset: u64,
            dst_ptr: [*]u8,
            byte_len: usize,
            convert_bf16_to_f32: bool = false,
            dst_f32_ptr: ?[*]f32 = null,
        };
        var jobs: std.ArrayList(ReadJob) = .empty;
        defer jobs.deinit(allocator);

        const Loader = struct {
            alloc: std.mem.Allocator,
            dev: *Device,
            file: *const Q4RfrtFile,
            jobs: *std.ArrayList(ReadJob),

            fn queueBuf(self: *@This(), name: []const u8, expected_dtype: rfrt_io.Q4DType) !Buffer {
                const e = try self.file.require(name);
                if (e.dtype != expected_dtype) return error.TensorDTypeMismatch;
                var buf = try self.dev.allocShared(@intCast(e.byte_len));
                errdefer buf.deinit();
                const slice = try buf.asBytesMut();
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = slice.ptr,
                    .byte_len = slice.len,
                });
                return buf;
            }

            fn queueBf16AsF32(self: *@This(), name: []const u8) !Buffer {
                const e = try self.file.require(name);
                if (e.dtype != .bf16) return error.TensorDTypeMismatch;
                const numel: usize = @intCast(e.byte_len / 2);
                var buf = try self.dev.allocShared(numel * @sizeOf(f32));
                errdefer buf.deinit();
                const f32_slice = try buf.asSliceMut(f32);
                try self.jobs.append(self.alloc, .{
                    .file_offset = e.data_offset,
                    .dst_ptr = @ptrCast(f32_slice.ptr),
                    .byte_len = @intCast(e.byte_len),
                    .convert_bf16_to_f32 = true,
                    .dst_f32_ptr = f32_slice.ptr,
                });
                return buf;
            }

            fn queueAffine(self: *@This(), prefix: []const u8, rows: usize, cols: usize) !MetalAffineG64Weight {
                var nb: [128]u8 = undefined;
                var w = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable, .u8);
                errdefer w.deinit();
                var s = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.scales", .{prefix}) catch unreachable, .bf16);
                errdefer s.deinit();
                const b = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.biases", .{prefix}) catch unreachable, .bf16);
                return .{ .rows = rows, .cols = cols, .weight = w, .scales = s, .biases = b };
            }

            fn queueHc(self: *@This(), prefix: []const u8, c: *const Qwen4Config, use_combine: bool) !MetalHcWeights {
                var nb: [128]u8 = undefined;
                const hc_dim = c.hcDim();
                const down_rows = c.hc_lowrank + (if (use_combine) c.hc_count else 0);
                var norm = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.hc_norm", .{prefix}) catch unreachable, .bf16);
                errdefer norm.deinit();
                var down = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.down", .{prefix}) catch unreachable, down_rows, hc_dim);
                errdefer down.deinit();
                const up = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.up", .{prefix}) catch unreachable, hc_dim, c.hc_lowrank);
                return .{ .hc_norm = norm, .down = down, .up = up, .use_combine = use_combine };
            }

            fn queueLayer(self: *@This(), prefix: []const u8, c: *const Qwen4Config, lt: config_mod.LayerType) !MetalLayerWeights {
                var nb: [128]u8 = undefined;
                const d = c.hidden_size;
                var attn_hc = try self.queueHc(std.fmt.bufPrint(&nb, "{s}.attn_hc", .{prefix}) catch unreachable, c, true);
                errdefer attn_hc.deinit();

                var attn: MetalLayerAttnWeights = switch (lt) {
                    .linear_attention => blk: {
                        var qkv = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.gdn.qkv", .{prefix}) catch unreachable, c.gdnConvDim(), d);
                        errdefer qkv.deinit();
                        var z = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.gdn.z", .{prefix}) catch unreachable, c.gdnValueDim(), d);
                        errdefer z.deinit();
                        var b = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.gdn.b", .{prefix}) catch unreachable, c.linear_num_value_heads, d);
                        errdefer b.deinit();
                        var a = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.gdn.a", .{prefix}) catch unreachable, c.linear_num_value_heads, d);
                        errdefer a.deinit();
                        var conv1d = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.conv1d", .{prefix}) catch unreachable);
                        errdefer conv1d.deinit();
                        var dt_bias = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.dt_bias", .{prefix}) catch unreachable);
                        errdefer dt_bias.deinit();
                        var a_log = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.a_log", .{prefix}) catch unreachable);
                        errdefer a_log.deinit();
                        var norm = try self.queueBf16AsF32(std.fmt.bufPrint(&nb, "{s}.gdn.norm", .{prefix}) catch unreachable);
                        errdefer norm.deinit();
                        const out = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.gdn.out", .{prefix}) catch unreachable, d, c.gdnValueDim());
                        break :blk .{ .linear_attention = .{
                            .in_proj_qkv = qkv,
                            .in_proj_z = z,
                            .in_proj_b = b,
                            .in_proj_a = a,
                            .conv1d_weight = conv1d,
                            .dt_bias = dt_bias,
                            .a_log = a_log,
                            .norm_weight = norm,
                            .out_proj = out,
                        } };
                    },
                    .full_attention => blk: {
                        var q = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.attn.q", .{prefix}) catch unreachable, c.qProjOutDim(), d);
                        errdefer q.deinit();
                        var k = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.attn.k", .{prefix}) catch unreachable, c.kvDim(), d);
                        errdefer k.deinit();
                        var v = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.attn.v", .{prefix}) catch unreachable, c.kvDim(), d);
                        errdefer v.deinit();
                        var o = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.attn.o", .{prefix}) catch unreachable, d, c.qDim());
                        errdefer o.deinit();
                        var qn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.q_norm", .{prefix}) catch unreachable, .bf16);
                        errdefer qn.deinit();
                        var kn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.k_norm", .{prefix}) catch unreachable, .bf16);
                        errdefer kn.deinit();
                        var iqk = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.attn.idx_qk", .{prefix}) catch unreachable, c.indexerProjOutDim(), d);
                        errdefer iqk.deinit();
                        var iqn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.idx_qn", .{prefix}) catch unreachable, .bf16);
                        errdefer iqn.deinit();
                        const ikn = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.attn.idx_kn", .{prefix}) catch unreachable, .bf16);
                        break :blk .{ .full_attention = .{
                            .q_proj = q,
                            .k_proj = k,
                            .v_proj = v,
                            .o_proj = o,
                            .q_norm = qn,
                            .k_norm = kn,
                            .indexer_qk_proj = iqk,
                            .indexer_q_norm = iqn,
                            .indexer_k_norm = ikn,
                        } };
                    },
                };
                errdefer attn.deinit();

                var mlp_hc = try self.queueHc(std.fmt.bufPrint(&nb, "{s}.mlp_hc", .{prefix}) catch unreachable, c, true);
                errdefer mlp_hc.deinit();

                var gate = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.moe.gate", .{prefix}) catch unreachable, .bf16);
                errdefer gate.deinit();
                var eg = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.moe.exp_gate", .{prefix}) catch unreachable, c.num_experts * c.moe_intermediate_size, d);
                errdefer eg.deinit();
                var eu = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.moe.exp_up", .{prefix}) catch unreachable, c.num_experts * c.moe_intermediate_size, d);
                errdefer eu.deinit();
                var ed = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.moe.exp_down", .{prefix}) catch unreachable, c.num_experts * d, c.moe_intermediate_size);
                errdefer ed.deinit();
                var sg = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.moe.sh_gate", .{prefix}) catch unreachable, c.shared_expert_intermediate_size, d);
                errdefer sg.deinit();
                var su = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.moe.sh_up", .{prefix}) catch unreachable, c.shared_expert_intermediate_size, d);
                errdefer su.deinit();
                var sd = try self.queueAffine(std.fmt.bufPrint(&nb, "{s}.moe.sh_down", .{prefix}) catch unreachable, d, c.shared_expert_intermediate_size);
                errdefer sd.deinit();
                const seg = try self.queueBuf(std.fmt.bufPrint(&nb, "{s}.moe.sh_egate", .{prefix}) catch unreachable, .bf16);

                return .{
                    .attn_hc = attn_hc,
                    .attn = attn,
                    .mlp_hc = mlp_hc,
                    .moe = .{
                        .router_gate = gate,
                        .experts_gate = eg,
                        .experts_up = eu,
                        .experts_down = ed,
                        .shared_gate = sg,
                        .shared_up = su,
                        .shared_down = sd,
                        .shared_expert_gate = seg,
                    },
                };
            }
        };

        var loader = Loader{ .alloc = allocator, .dev = device, .file = &rfrt, .jobs = &jobs };

        var embed = try loader.queueAffine("embed_tokens", cfg.vocab_size, cfg.hidden_size);
        errdefer embed.deinit();

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit();
            allocator.free(layers);
        }
        var pfx_buf: [32]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            const pfx = std.fmt.bufPrint(&pfx_buf, "L{d}", .{li}) catch unreachable;
            layers[li] = try loader.queueLayer(pfx, &cfg, cfg.layer_types[li]);
            built += 1;
        }

        var ple: ?MetalPleWeights = null;
        errdefer if (ple) |*p| p.deinit();
        if (cfg.has_ple) {
            var kp = try loader.queueAffine("ple.key_proj", cfg.hcDim(), cfg.ple_embed_dim);
            errdefer kp.deinit();
            var vp = try loader.queueAffine("ple.value_proj", cfg.hidden_size, cfg.ple_embed_dim);
            errdefer vp.deinit();
            var nk = try loader.queueBuf("ple.norm_key", .bf16);
            errdefer nk.deinit();
            var nq = try loader.queueBuf("ple.norm_query", .bf16);
            errdefer nq.deinit();
            var nc = try loader.queueBuf("ple.norm_conv", .bf16);
            errdefer nc.deinit();
            const cw = try loader.queueBuf("ple.conv1d", .bf16);
            ple = .{
                .key_proj = kp,
                .value_proj = vp,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .conv1d_weight = cw,
            };
        }

        var hc_mixer = try loader.queueHc("hc_mixer", &cfg, false);
        errdefer hc_mixer.deinit();

        var lm_head: ?MetalAffineG64Weight = null;
        errdefer if (lm_head) |*lm| lm.deinit();
        if (!cfg.tie_word_embeddings) {
            lm_head = try loader.queueAffine("lm_head", cfg.vocab_size, cfg.hidden_size);
        }

        var mtp: ?MetalMtpWeights = null;
        errdefer if (mtp) |*m| m.deinit();
        if (cfg.has_mtp) {
            var pne = try loader.queueBuf("mtp.pre_fc_norm_emb", .bf16);
            errdefer pne.deinit();
            var pnh = try loader.queueBuf("mtp.pre_fc_norm_hid", .bf16);
            errdefer pnh.deinit();
            var fe = try loader.queueAffine("mtp.fc_emb", cfg.hidden_size, cfg.hidden_size);
            errdefer fe.deinit();
            var fh = try loader.queueAffine("mtp.fc_hid", cfg.hidden_size, cfg.hidden_size);
            errdefer fh.deinit();
            var ml = try loader.queueLayer("mtp.L0", &cfg, .full_attention);
            errdefer ml.deinit();
            const mm = try loader.queueHc("mtp.hc_mixer", &cfg, false);
            mtp = .{
                .pre_fc_norm_embedding = pne,
                .pre_fc_norm_hidden = pnh,
                .fc_embedding = fe,
                .fc_hidden = fh,
                .layer = ml,
                .hc_mixer = mm,
            };
        }

        // Execute all GPU weight pread jobs across 8 parallel threads!
        var next_job = std.atomic.Value(usize).init(0);
        var failed = std.atomic.Value(bool).init(false);
        const WorkerCtx = struct {
            fd: std.posix.fd_t,
            jobs: []const ReadJob,
            next_job: *std.atomic.Value(usize),
            failed: *std.atomic.Value(bool),

            fn run(ctx: *@This()) void {
                while (true) {
                    const idx = ctx.next_job.fetchAdd(1, .monotonic);
                    if (idx >= ctx.jobs.len) break;
                    if (ctx.failed.load(.monotonic)) break;
                    const job = ctx.jobs[idx];
                    if (job.convert_bf16_to_f32) {
                        // Read raw BF16 into upper half of the F32 buffer, then expand in-place backwards!
                        const f32_ptr = job.dst_f32_ptr.?;
                        const numel = job.byte_len / 2;
                        const dst_bytes: [*]u8 = @ptrCast(f32_ptr);
                        const tmp_slice = dst_bytes[job.byte_len .. job.byte_len * 2];
                        preadAll(ctx.fd, job.file_offset, tmp_slice) catch {
                            ctx.failed.store(true, .monotonic);
                            return;
                        };
                        const src_u16: [*]const u16 = @ptrCast(@alignCast(tmp_slice.ptr));
                        for (0..numel) |i| {
                            f32_ptr[i] = config_mod.bf16ToF32(src_u16[i]);
                        }
                    } else {
                        preadAll(ctx.fd, job.file_offset, job.dst_ptr[0..job.byte_len]) catch {
                            ctx.failed.store(true, .monotonic);
                            return;
                        };
                    }
                }
            }
        };

        var wctx = WorkerCtx{
            .fd = rfrt.file.handle,
            .jobs = jobs.items,
            .next_job = &next_job,
            .failed = &failed,
        };
        const n_threads: usize = @min(@as(usize, 8), @max(@as(usize, 1), jobs.items.len));
        var threads: [8]?std.Thread = @splat(null);
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx}) catch null;
        }
        WorkerCtx.run(&wctx);
        for (0..n_threads - 1) |ti| {
            if (threads[ti]) |t| t.join();
        }
        if (failed.load(.monotonic)) return error.TruncatedFile;

        // Zero-VRAM CPU mmap of Zone 1 (Engram tables)
        var engram_mmap: ?Qwen4EngramMmap = null;
        errdefer if (engram_mmap) |*m| m.deinit();
        if (cfg.has_ple) {
            engram_mmap = try Qwen4EngramMmap.init(&rfrt);
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .embed_tokens = embed,
            .layers = layers,
            .ple = ple,
            .hc_mixer = hc_mixer,
            .lm_head = lm_head,
            .mtp = mtp,
            .engram_mmap = engram_mmap,
            .engram_rfrt = if (cfg.has_ple) rfrt else blk: {
                rfrt.deinit();
                break :blk null;
            },
            .engram_hash_spec = if (cfg.has_ple) config_mod.EngramHashSpec.init(&cfg, 0) else null,
        };
    }
};

fn preadAll(fd: std.posix.fd_t, offset: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(@as(usize, 32 * 1024 * 1024), dst.len - done);
        const rc = std.c.pread(fd, dst[done..].ptr, want, @intCast(offset + done));
        if (rc <= 0) return error.TruncatedFile;
        done += @intCast(rc);
    }
}

fn allocSharedCopy(device: *Device, src: []const u8) MetalError!Buffer {
    var buf = try device.allocShared(src.len);
    errdefer buf.deinit();
    const dst = try buf.asBytesMut();
    @memcpy(dst, src);
    return buf;
}

fn allocSharedBf16FromF32(device: *Device, src: []const f32) MetalError!Buffer {
    var buf = try device.allocShared(src.len * @sizeOf(u16));
    errdefer buf.deinit();
    const dst = try buf.asSliceMut(u16);
    for (src, 0..) |v, i| dst[i] = config_mod.f32ToBf16(v);
    return buf;
}

fn uploadHcFromHost(device: *Device, hc: *const config_mod.HcHostWeights) MetalError!MetalHcWeights {
    var norm = try allocSharedBf16FromF32(device, hc.hc_norm);
    errdefer norm.deinit();
    var down = try MetalAffineG64Weight.uploadFromHost(device, &hc.input_mix_weight_down);
    errdefer down.deinit();
    const up = try MetalAffineG64Weight.uploadFromHost(device, &hc.input_mix_weight_up);
    return .{ .hc_norm = norm, .down = down, .up = up, .use_combine = hc.use_combine };
}

fn uploadLayerFromHost(device: *Device, hl: *const config_mod.Qwen4LayerHostWeights) MetalError!MetalLayerWeights {
    var attn_hc = try uploadHcFromHost(device, &hl.attn_hc);
    errdefer attn_hc.deinit();

    var attn: MetalLayerAttnWeights = switch (hl.attn) {
        .linear_attention => |*gw| blk: {
            var qkv = try MetalAffineG64Weight.uploadFromHost(device, &gw.in_proj_qkv);
            errdefer qkv.deinit();
            var z = try MetalAffineG64Weight.uploadFromHost(device, &gw.in_proj_z);
            errdefer z.deinit();
            var b = try MetalAffineG64Weight.uploadFromHost(device, &gw.in_proj_b);
            errdefer b.deinit();
            var a = try MetalAffineG64Weight.uploadFromHost(device, &gw.in_proj_a);
            errdefer a.deinit();
            var conv1d = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.conv1d_weight));
            errdefer conv1d.deinit();
            var dt_bias = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.dt_bias));
            errdefer dt_bias.deinit();
            var a_log = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.a_log));
            errdefer a_log.deinit();
            var norm = try allocSharedCopy(device, std.mem.sliceAsBytes(gw.norm_weight));
            errdefer norm.deinit();
            const out = try MetalAffineG64Weight.uploadFromHost(device, &gw.out_proj);
            break :blk .{ .linear_attention = .{
                .in_proj_qkv = qkv,
                .in_proj_z = z,
                .in_proj_b = b,
                .in_proj_a = a,
                .conv1d_weight = conv1d,
                .dt_bias = dt_bias,
                .a_log = a_log,
                .norm_weight = norm,
                .out_proj = out,
            } };
        },
        .full_attention => |*aw| blk: {
            var q = try MetalAffineG64Weight.uploadFromHost(device, &aw.q_proj);
            errdefer q.deinit();
            var k = try MetalAffineG64Weight.uploadFromHost(device, &aw.k_proj);
            errdefer k.deinit();
            var v = try MetalAffineG64Weight.uploadFromHost(device, &aw.v_proj);
            errdefer v.deinit();
            var o = try MetalAffineG64Weight.uploadFromHost(device, &aw.o_proj);
            errdefer o.deinit();
            var qn = try allocSharedBf16FromF32(device, aw.q_norm);
            errdefer qn.deinit();
            var kn = try allocSharedBf16FromF32(device, aw.k_norm);
            errdefer kn.deinit();
            var iqk = try MetalAffineG64Weight.uploadFromHost(device, &aw.indexer_qk_proj);
            errdefer iqk.deinit();
            var iqn = try allocSharedBf16FromF32(device, aw.indexer_q_norm);
            errdefer iqn.deinit();
            const ikn = try allocSharedBf16FromF32(device, aw.indexer_k_norm);
            break :blk .{ .full_attention = .{
                .q_proj = q,
                .k_proj = k,
                .v_proj = v,
                .o_proj = o,
                .q_norm = qn,
                .k_norm = kn,
                .indexer_qk_proj = iqk,
                .indexer_q_norm = iqn,
                .indexer_k_norm = ikn,
            } };
        },
    };
    errdefer attn.deinit();

    var mlp_hc = try uploadHcFromHost(device, &hl.mlp_hc);
    errdefer mlp_hc.deinit();

    var gate = try allocSharedBf16FromF32(device, hl.moe.router_gate);
    errdefer gate.deinit();
    var eg = try MetalAffineG64Weight.uploadFromHost(device, &hl.moe.experts_gate);
    errdefer eg.deinit();
    var eu = try MetalAffineG64Weight.uploadFromHost(device, &hl.moe.experts_up);
    errdefer eu.deinit();
    var ed = try MetalAffineG64Weight.uploadFromHost(device, &hl.moe.experts_down);
    errdefer ed.deinit();
    var sg = try MetalAffineG64Weight.uploadFromHost(device, &hl.moe.shared_gate);
    errdefer sg.deinit();
    var su = try MetalAffineG64Weight.uploadFromHost(device, &hl.moe.shared_up);
    errdefer su.deinit();
    var sd = try MetalAffineG64Weight.uploadFromHost(device, &hl.moe.shared_down);
    errdefer sd.deinit();
    const seg = try allocSharedBf16FromF32(device, hl.moe.shared_expert_gate);

    return .{
        .attn_hc = attn_hc,
        .attn = attn,
        .mlp_hc = mlp_hc,
        .moe = .{
            .router_gate = gate,
            .experts_gate = eg,
            .experts_up = eu,
            .experts_down = ed,
            .shared_gate = sg,
            .shared_up = su,
            .shared_down = sd,
            .shared_expert_gate = seg,
        },
    };
}
