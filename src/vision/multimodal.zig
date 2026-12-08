const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const generation = @import("../generation/mod.zig");
const config_mod = @import("config.zig");
const vit_cpu = @import("vit_cpu.zig");

const PhotonConfig = photon.PhotonConfig;
const GenerationSession = generation.GenerationSession;
const MAX_LEVELS = generation.MAX_LEVELS;
const VisionConfig = config_mod.VisionConfig;
const InjectionLevel = config_mod.InjectionLevel;
const VisionWeights = vit_cpu.VisionWeights;

pub const MultimodalError = error{
    ModelDoesNotSupportVision,
    VisionTowerReleased,
} || vit_cpu.VitError ||
    config_mod.VisionConfigError ||
    generation.Error;

/// Reference to a normalized FP32 image tensor (`[T_tiles, 3, H, W]` or `[3, H, W]`).
pub const ImageTiles = struct {
    tiles_nchw: *const core.HostTensor,

    pub fn tileDims(self: ImageTiles) MultimodalError!struct { num_tiles: usize, h: usize, w: usize } {
        if (self.tiles_nchw.desc.dtype != .f32) return error.InvalidDType;
        if (self.tiles_nchw.desc.shape.rank == 4) {
            if (self.tiles_nchw.desc.shape.dims[1] != 3) return error.InvalidInputShape;
            const t = self.tiles_nchw.desc.shape.dims[0];
            if (t == 0) return error.InvalidInputShape;
            return .{
                .num_tiles = t,
                .h = self.tiles_nchw.desc.shape.dims[2],
                .w = self.tiles_nchw.desc.shape.dims[3],
            };
        }
        if (self.tiles_nchw.desc.shape.rank == 3) {
            if (self.tiles_nchw.desc.shape.dims[0] != 3) return error.InvalidInputShape;
            return .{
                .num_tiles = 1,
                .h = self.tiles_nchw.desc.shape.dims[1],
                .w = self.tiles_nchw.desc.shape.dims[2],
            };
        }
        return error.InvalidInputShape;
    }

    pub fn visualTokenCount(self: ImageTiles, cfg: *const VisionConfig) MultimodalError!usize {
        const dims = try self.tileDims();
        const p: usize = cfg.patch_size;
        const s: usize = cfg.spatial_merge_size;
        const stride = p * s;
        if (stride == 0 or dims.h < stride or dims.w < stride or dims.h % stride != 0 or dims.w % stride != 0) {
            return error.InvalidInputShape;
        }
        const n_v_per_tile = (dims.h / stride) * (dims.w / stride);
        return std.math.mul(usize, dims.num_tiles, n_v_per_tile) catch error.IntegerOverflow;
    }
};

/// Typed multimodal prompt segment (ADR-0001 §2.3): text tokens or normalized image tiles.
pub const PromptSegment = union(enum) {
    text: []const u32,
    image: ImageTiles,
};

pub const MultimodalPrefillOptions = struct {
    /// Explicit pad token ID used ONLY to right-pad a closed pre-image text chunk (max C_1 - 1 tokens).
    pad_token_id: u32 = 0,
};

pub const MultimodalPrefillReport = struct {
    visual_tokens_injected: usize = 0,
    text_tokens_ingested: usize = 0,
    align_pad_tokens: usize = 0,
    level1_stream_len: usize = 0,
    vision_dispatches: u64 = 0,
};

/// Planned item inside the unified injection stream (`A^(1)` for Path C, `X^(0)` for Path A, `A^(L)` for Path B).
pub const PlannedItem = union(enum) {
    /// Padded text tokens (always an exact multiple of the alignment stride) to encode into the stream.
    text_tokens: []u32,
    /// Image segment index into `segments` whose ViT output occupies `visual_tokens` stream slots.
    image: struct {
        segment_idx: usize,
        visual_tokens: usize,
    },
};

/// Shared deterministic alignment plan for both CPU and Metal multimodal prefill (ADR-0001 §2.2–§2.3).
pub const MultimodalPlan = struct {
    allocator: std.mem.Allocator,
    has_images: bool,
    injection_level_resolved: u32,
    items: std.ArrayList(PlannedItem),
    tail_open_tokens: []u32,
    visual_tokens_total: usize,
    text_tokens_total: usize,
    align_pad_tokens: usize,
    /// Level counts `q_counts[1..L]` and open remainders `r_counts[0..L-1]`.
    q_counts: [MAX_LEVELS + 1]usize,
    r_counts: [MAX_LEVELS]usize,
    /// Total stream length at the injection level (`X^(0)` len for level 0, `A^(1)` len for level 1, `A^(L)` len for level L).
    injection_stream_len: usize,

    pub fn deinit(self: *MultimodalPlan) void {
        for (self.items.items) |item| {
            switch (item) {
                .text_tokens => |toks| self.allocator.free(toks),
                .image => {},
            }
        }
        self.items.deinit(self.allocator);
        if (self.tail_open_tokens.len > 0) self.allocator.free(self.tail_open_tokens);
        self.tail_open_tokens = &.{};
    }
};

/// Computes the exact chunk-boundary alignment plan for `segments` matching ADR-0001 §2.3.
pub fn planMultimodalSegments(
    allocator: std.mem.Allocator,
    lm_cfg: *const PhotonConfig,
    vis_cfg: *const VisionConfig,
    max_context_tokens: usize,
    segments: []const PromptSegment,
    opts: MultimodalPrefillOptions,
) MultimodalError!MultimodalPlan {
    try vis_cfg.validate();
    const num_levels = lm_cfg.num_levels;
    const inj_resolved = try vis_cfg.injection_level.resolve(@intCast(num_levels));
    const expected_dim: usize = if (inj_resolved == 0) lm_cfg.d_0_enc else lm_cfg.d_model;
    if (vis_cfg.lm_hidden_dim != expected_dim) return error.InvalidVisionConfig;
    if (opts.pad_token_id >= lm_cfg.vocab_size) return error.TokenIdOutOfRange;

    var last_image_idx: ?usize = null;
    for (segments, 0..) |seg, i| {
        switch (seg) {
            .text => |toks| {
                for (toks) |t| {
                    if (t >= lm_cfg.vocab_size) return error.TokenIdOutOfRange;
                }
            },
            .image => |img| {
                _ = try img.visualTokenCount(vis_cfg);
                last_image_idx = i;
            },
        }
    }

    var items: std.ArrayList(PlannedItem) = .empty;
    errdefer {
        for (items.items) |it| {
            switch (it) {
                .text_tokens => |toks| allocator.free(toks),
                .image => {},
            }
        }
        items.deinit(allocator);
    }

    var cum_strides: [MAX_LEVELS + 1]usize = @splat(0);
    cum_strides[0] = 1;
    for (1..num_levels + 1) |l| {
        cum_strides[l] = try lm_cfg.cumStride(l);
    }

    // Text-only degenerate case (no images in segments)
    if (last_image_idx == null) {
        var total_text: usize = 0;
        for (segments) |seg| total_text += seg.text.len;
        if (total_text > max_context_tokens) return error.ContextLengthExceeded;

        const all_toks = try allocator.alloc(u32, total_text);
        errdefer allocator.free(all_toks);
        var pos: usize = 0;
        for (segments) |seg| {
            @memcpy(all_toks[pos .. pos + seg.text.len], seg.text);
            pos += seg.text.len;
        }
        return .{
            .allocator = allocator,
            .has_images = false,
            .injection_level_resolved = inj_resolved,
            .items = items,
            .tail_open_tokens = all_toks,
            .visual_tokens_total = 0,
            .text_tokens_total = total_text,
            .align_pad_tokens = 0,
            .q_counts = @splat(0),
            .r_counts = @splat(0),
            .injection_stream_len = 0,
        };
    }

    const last_img = last_image_idx.?;
    const c1 = lm_cfg.chunk_sizes[0];
    const align_stride: usize = if (inj_resolved == 0)
        1
    else if (inj_resolved == 1)
        c1
    else
        cum_strides[inj_resolved];

    var visual_tokens_total: usize = 0;
    var text_tokens_total: usize = 0;
    var align_pad_tokens: usize = 0;
    var inj_stream_len: usize = 0;

    // 1. Segments up to and including last_image_idx
    var pending_text: std.ArrayList(u32) = .empty;
    defer pending_text.deinit(allocator);

    for (0..last_img + 1) |idx| {
        switch (segments[idx]) {
            .text => |toks| {
                try pending_text.appendSlice(allocator, toks);
                text_tokens_total += toks.len;
            },
            .image => |img| {
                // Flush any accumulated pre-image text right-padded to `align_stride`
                if (pending_text.items.len > 0) {
                    const rem = pending_text.items.len % align_stride;
                    const pad = if (rem == 0) 0 else align_stride - rem;
                    const padded_len = pending_text.items.len + pad;
                    const buf = try allocator.alloc(u32, padded_len);
                    errdefer allocator.free(buf);
                    @memcpy(buf[0..pending_text.items.len], pending_text.items);
                    if (pad > 0) @memset(buf[pending_text.items.len..], opts.pad_token_id);
                    try items.append(allocator, .{ .text_tokens = buf });
                    align_pad_tokens += pad;
                    inj_stream_len += padded_len / align_stride;
                    pending_text.clearRetainingCapacity();
                }

                const n_v = try img.visualTokenCount(vis_cfg);
                try items.append(allocator, .{ .image = .{ .segment_idx = idx, .visual_tokens = n_v } });
                visual_tokens_total += n_v;
                inj_stream_len += n_v;
            },
        }
    }

    // For injection_level == 0 (Path A): ensure all pre-tail X^(0) entries close cleanly on a C_1 boundary
    // so no image vector ever remains inside the active open local-decoder window (ADR-0001 §2.2).
    if (inj_resolved == 0) {
        const rem0 = inj_stream_len % c1;
        if (rem0 > 0) {
            const pad = c1 - rem0;
            const buf = try allocator.alloc(u32, pad);
            errdefer allocator.free(buf);
            @memset(buf, opts.pad_token_id);
            try items.append(allocator, .{ .text_tokens = buf });
            align_pad_tokens += pad;
            inj_stream_len += pad;
        }
    }

    // 2. Trailing post-image text segments (ZERO padding!)
    var tail_all: std.ArrayList(u32) = .empty;
    defer tail_all.deinit(allocator);
    for (last_img + 1..segments.len) |idx| {
        switch (segments[idx]) {
            .text => |toks| {
                try tail_all.appendSlice(allocator, toks);
                text_tokens_total += toks.len;
            },
            .image => unreachable,
        }
    }

    var q_counts: [MAX_LEVELS + 1]usize = @splat(0);
    var r_counts: [MAX_LEVELS]usize = @splat(0);
    var tail_open: []u32 = &.{};

    if (inj_resolved == 0) {
        const tail_full_chunks = tail_all.items.len / c1;
        const tail_full_toks = tail_full_chunks * c1;
        const r1 = tail_all.items.len % c1;
        if (tail_full_toks > 0) {
            const buf = try allocator.dupe(u32, tail_all.items[0..tail_full_toks]);
            errdefer allocator.free(buf);
            try items.append(allocator, .{ .text_tokens = buf });
            inj_stream_len += tail_full_toks;
        }
        if (r1 > 0) {
            tail_open = try allocator.dupe(u32, tail_all.items[tail_full_toks..]);
        }
        std.debug.assert(inj_stream_len % c1 == 0);
        const m1 = inj_stream_len / c1;
        const m1_max = max_context_tokens / c1;
        if (m1 > m1_max or (m1 * c1 + r1) > max_context_tokens) {
            if (tail_open.len > 0) allocator.free(tail_open);
            return error.ContextLengthExceeded;
        }
        q_counts[0] = inj_stream_len + r1;
        q_counts[1] = m1;
        r_counts[0] = r1;
        for (1..num_levels) |lvl| {
            q_counts[lvl + 1] = q_counts[lvl] / lm_cfg.chunk_sizes[lvl];
            r_counts[lvl] = q_counts[lvl] % lm_cfg.chunk_sizes[lvl];
        }
    } else if (inj_resolved == 1) {
        const tail_full_chunks = tail_all.items.len / c1;
        const tail_full_toks = tail_full_chunks * c1;
        const r1 = tail_all.items.len % c1;
        if (tail_full_toks > 0) {
            const buf = try allocator.dupe(u32, tail_all.items[0..tail_full_toks]);
            errdefer allocator.free(buf);
            try items.append(allocator, .{ .text_tokens = buf });
            inj_stream_len += tail_full_chunks;
        }
        if (r1 > 0) {
            tail_open = try allocator.dupe(u32, tail_all.items[tail_full_toks..]);
        }
        const m1 = inj_stream_len;
        const m1_max = max_context_tokens / c1;
        if (m1 > m1_max or (m1 * c1 + r1) > max_context_tokens) {
            if (tail_open.len > 0) allocator.free(tail_open);
            return error.ContextLengthExceeded;
        }
        q_counts[0] = m1 * c1 + r1;
        q_counts[1] = m1;
        r_counts[0] = r1;
        for (1..num_levels) |lvl| {
            q_counts[lvl + 1] = q_counts[lvl] / lm_cfg.chunk_sizes[lvl];
            r_counts[lvl] = q_counts[lvl] % lm_cfg.chunk_sizes[lvl];
        }
    } else {
        // Path B: Direct top-level injection (`inj_resolved == num_levels >= 2`).
        // Trailing text full meta-contexts enter `A^(L)` while open tokens populate lower open states.
        const b_stride = cum_strides[num_levels];
        const tail_full_meta = tail_all.items.len / b_stride;
        const tail_full_toks = tail_full_meta * b_stride;
        if (tail_full_toks > 0) {
            const buf = try allocator.dupe(u32, tail_all.items[0..tail_full_toks]);
            errdefer allocator.free(buf);
            try items.append(allocator, .{ .text_tokens = buf });
            inj_stream_len += tail_full_meta;
        }
        const tail_rem = tail_all.items.len - tail_full_toks;
        if (tail_rem > 0) {
            tail_open = try allocator.dupe(u32, tail_all.items[tail_full_toks..]);
        }
        const m_top = inj_stream_len;
        const m_top_max = max_context_tokens / b_stride;
        if (m_top > m_top_max or (m_top * b_stride + tail_rem) > max_context_tokens) {
            if (tail_open.len > 0) allocator.free(tail_open);
            return error.ContextLengthExceeded;
        }
        q_counts[num_levels] = m_top;
        // Trailing partial tokens beyond the last closed meta-context
        q_counts[0] = m_top * b_stride + tail_rem;
        var rem_running = tail_rem;
        for (0..num_levels) |lvl| {
            r_counts[lvl] = rem_running % lm_cfg.chunk_sizes[lvl];
            rem_running = rem_running / lm_cfg.chunk_sizes[lvl];
        }
    }

    return .{
        .allocator = allocator,
        .has_images = true,
        .injection_level_resolved = inj_resolved,
        .items = items,
        .tail_open_tokens = tail_open,
        .visual_tokens_total = visual_tokens_total,
        .text_tokens_total = text_tokens_total,
        .align_pad_tokens = align_pad_tokens,
        .q_counts = q_counts,
        .r_counts = r_counts,
        .injection_stream_len = inj_stream_len,
    };
}

/// Pure-Zig FP32 CPU reference multimodal prefill supporting Path C (`injection_level = 1` default),
/// Path A (`level_0`), and Path B (`level_top`), matching `MetalSession.prefillMultimodal` to `<= 1e-4`.
pub fn prefillMultimodalCpu(
    session: *GenerationSession,
    vision_weights: ?*const VisionWeights,
    segments: []const PromptSegment,
    opts: MultimodalPrefillOptions,
) MultimodalError!MultimodalPrefillReport {
    if (session.cancelled) return error.Cancelled;
    const cfg = session.modelConfig();

    // Check if any image segment exists
    var any_image = false;
    for (segments) |seg| {
        if (seg == .image) {
            any_image = true;
            break;
        }
    }

    if (!any_image) {
        var total_text: usize = 0;
        for (segments) |seg| total_text += seg.text.len;
        const flat = try session.allocator.alloc(u32, total_text);
        defer session.allocator.free(flat);
        var pos: usize = 0;
        for (segments) |seg| {
            @memcpy(flat[pos .. pos + seg.text.len], seg.text);
            pos += seg.text.len;
        }
        try generation.runPrefill(session, flat);
        return .{
            .visual_tokens_injected = 0,
            .text_tokens_ingested = total_text,
            .align_pad_tokens = 0,
            .level1_stream_len = total_text / cfg.chunk_sizes[0],
            .vision_dispatches = 0,
        };
    }

    const vw = vision_weights orelse return error.ModelDoesNotSupportVision;
    var plan = try planMultimodalSegments(
        session.allocator,
        cfg,
        &vw.config,
        session.config.max_context_tokens,
        segments,
        opts,
    );
    defer plan.deinit();

    const allocator = session.allocator;
    const weights_ref = session.weights_ref;
    const num_levels = cfg.num_levels;
    const top_lvl = num_levels - 1;
    const d_model = cfg.d_model;
    const d_0_dec = cfg.d0Dec();
    const c1 = cfg.chunk_sizes[0];
    const inj = plan.injection_level_resolved;

    // Validate required encoder weights before mutating session state
    if (plan.items.items.len > 0) {
        _ = try weights_ref.encEmbed();
        for (0..num_levels) |lvl| {
            _ = try weights_ref.chunker(lvl);
            _ = try weights_ref.encoder(lvl);
        }
    }

    try session.reset();

    var enc_outputs: [MAX_LEVELS][]f32 = @splat(&.{});
    defer {
        for (enc_outputs[0..num_levels]) |buf| {
            if (buf.len > 0) allocator.free(buf);
        }
    }

    const enc_emb_table = try (try weights_ref.encEmbed()).asSliceConst(f32);

    if (inj == 0 or inj == 1) {
        // Build unified A^(1) stream `[m1, d_model]`
        const m1 = plan.q_counts[1];
        const a1_buf = try allocator.alloc(f32, m1 * d_model);
        defer allocator.free(a1_buf);

        if (inj == 0) {
            // Path A: build X^(0) `[m1 * C_1, D_0_enc]`, then chunk via chunker[0] -> A^(1)
            const x0_buf = try allocator.alloc(f32, plan.injection_stream_len * cfg.d_0_enc);
            defer allocator.free(x0_buf);
            var cursor: usize = 0;
            for (plan.items.items) |item| {
                switch (item) {
                    .text_tokens => |toks| {
                        try photon.ops.embedLookup(toks, enc_emb_table, cfg.vocab_size, cfg.d_0_enc, x0_buf[cursor * cfg.d_0_enc .. (cursor + toks.len) * cfg.d_0_enc]);
                        cursor += toks.len;
                    },
                    .image => |im| {
                        var vis_out = try encodeImageSegmentCpu(allocator, vw, segments[im.segment_idx].image);
                        defer vis_out.deinit();
                        const vis_s = try vis_out.asSliceConst(f32);
                        @memcpy(x0_buf[cursor * cfg.d_0_enc .. (cursor + im.visual_tokens) * cfg.d_0_enc], vis_s);
                        cursor += im.visual_tokens;
                    },
                }
            }
            std.debug.assert(cursor == plan.injection_stream_len);
            if (m1 > 0) {
                try photon.ops.chunkerForward(
                    allocator,
                    try weights_ref.chunker(0),
                    x0_buf,
                    m1,
                    c1,
                    cfg.d_0_enc,
                    d_model,
                    cfg.norm_eps,
                    a1_buf,
                );
                session.counters.chunker_invocations[0] += @intCast(m1);
                session.counters.chunker_prefill_invocations[0] += @intCast(m1);
            }
        } else {
            // Path C (default): build A^(1) directly from closed text chunks + projected visual vectors!
            var cursor: usize = 0;
            for (plan.items.items) |item| {
                switch (item) {
                    .text_tokens => |toks| {
                        const n_chunks = toks.len / c1;
                        const x0_tmp = try allocator.alloc(f32, toks.len * cfg.d_0_enc);
                        defer allocator.free(x0_tmp);
                        try photon.ops.embedLookup(toks, enc_emb_table, cfg.vocab_size, cfg.d_0_enc, x0_tmp);
                        try photon.ops.chunkerForward(
                            allocator,
                            try weights_ref.chunker(0),
                            x0_tmp,
                            n_chunks,
                            c1,
                            cfg.d_0_enc,
                            d_model,
                            cfg.norm_eps,
                            a1_buf[cursor * d_model .. (cursor + n_chunks) * d_model],
                        );
                        session.counters.chunker_invocations[0] += @intCast(n_chunks);
                        session.counters.chunker_prefill_invocations[0] += @intCast(n_chunks);
                        cursor += n_chunks;
                    },
                    .image => |im| {
                        var vis_out = try encodeImageSegmentCpu(allocator, vw, segments[im.segment_idx].image);
                        defer vis_out.deinit();
                        const vis_s = try vis_out.asSliceConst(f32);
                        @memcpy(a1_buf[cursor * d_model .. (cursor + im.visual_tokens) * d_model], vis_s);
                        cursor += im.visual_tokens;
                    },
                }
            }
            std.debug.assert(cursor == m1);
        }

        // Run causal PHOTON encoders bottom-up (lvl = 0 .. num_levels - 1)
        for (0..num_levels) |lvl| {
            const num_full = plan.q_counts[lvl + 1];
            if (num_full == 0) continue;

            const enc_in = if (lvl == 0)
                a1_buf
            else blk: {
                const c_l = cfg.chunk_sizes[lvl];
                const agg = try allocator.alloc(f32, num_full * d_model);
                errdefer allocator.free(agg);
                try photon.ops.chunkerForward(
                    allocator,
                    try weights_ref.chunker(lvl),
                    enc_outputs[lvl - 1][0 .. num_full * c_l * d_model],
                    num_full,
                    c_l,
                    d_model,
                    d_model,
                    cfg.norm_eps,
                    agg,
                );
                session.counters.chunker_invocations[lvl] += @intCast(num_full);
                session.counters.chunker_prefill_invocations[lvl] += @intCast(num_full);
                break :blk agg;
            };
            defer if (lvl > 0) allocator.free(enc_in);

            const enc_out = try allocator.alloc(f32, num_full * d_model);
            enc_outputs[lvl] = enc_out;

            try generation.prefill.cachedTransformerStackForward(
                allocator,
                cfg,
                try weights_ref.encoder(lvl),
                &session.enc_kv[lvl],
                enc_in,
                num_full,
                enc_out,
            );
            session.counters.encoder_invocations[lvl] += @intCast(num_full);
            session.counters.enc_prefill_invocations[lvl] += @intCast(num_full);
            session.counters.cache_updates[lvl] += @intCast(num_full);
        }

        // Save trailing open states
        session.open_tokens_len = plan.r_counts[0];
        if (plan.r_counts[0] > 0) {
            @memcpy(session.open_tokens[0..plan.r_counts[0]], plan.tail_open_tokens[0..plan.r_counts[0]]);
            if (session.meta_pending_tokens.len > 0) {
                @memcpy(session.meta_pending_tokens[0..plan.r_counts[0]], plan.tail_open_tokens[0..plan.r_counts[0]]);
            }
        }
        session.meta_pending_len = if (session.meta_pending_tokens.len > 0) plan.r_counts[0] else 0;

        for (1..num_levels) |lvl| {
            const open_cnt = plan.r_counts[lvl];
            session.open_enc_counts[lvl] = open_cnt;
            if (open_cnt > 0) {
                const start_idx = plan.q_counts[lvl + 1] * cfg.chunk_sizes[lvl];
                const src_start = start_idx * d_model;
                const copy_len = open_cnt * d_model;
                @memcpy(session.open_enc_states[lvl][0..copy_len], enc_outputs[lvl - 1][src_start .. src_start + copy_len]);
            }
        }
    } else {
        // Path B: Direct top-level A^(L) injection (`inj == num_levels >= 2`)
        const m_top = plan.q_counts[num_levels];
        const a_top = try allocator.alloc(f32, m_top * d_model);
        defer allocator.free(a_top);
        var cursor: usize = 0;

        for (plan.items.items) |item| {
            switch (item) {
                .text_tokens => |toks| {
                    // Run closed meta-contexts bottom-up through levels 0 .. top_lvl - 1 -> chunker[top_lvl]
                    const n_meta = toks.len / session.cum_strides[num_levels];
                    var prev_buf: []f32 = try allocator.alloc(f32, toks.len * cfg.d_0_enc);
                    defer allocator.free(prev_buf);
                    try photon.ops.embedLookup(toks, enc_emb_table, cfg.vocab_size, cfg.d_0_enc, prev_buf);
                    var prev_dim = cfg.d_0_enc;
                    var prev_count = toks.len;

                    for (0..top_lvl) |lvl| {
                        const c_l = cfg.chunk_sizes[lvl];
                        const n_chunks = prev_count / c_l;
                        const agg = try allocator.alloc(f32, n_chunks * d_model);
                        defer allocator.free(agg);
                        try photon.ops.chunkerForward(
                            allocator,
                            try weights_ref.chunker(lvl),
                            prev_buf,
                            n_chunks,
                            c_l,
                            prev_dim,
                            d_model,
                            cfg.norm_eps,
                            agg,
                        );
                        session.counters.chunker_invocations[lvl] += @intCast(n_chunks);
                        session.counters.chunker_prefill_invocations[lvl] += @intCast(n_chunks);

                        const enc_out = try allocator.alloc(f32, n_chunks * d_model);
                        errdefer allocator.free(enc_out);
                        try generation.prefill.cachedTransformerStackForward(
                            allocator,
                            cfg,
                            try weights_ref.encoder(lvl),
                            &session.enc_kv[lvl],
                            agg,
                            n_chunks,
                            enc_out,
                        );
                        session.counters.encoder_invocations[lvl] += @intCast(n_chunks);
                        session.counters.enc_prefill_invocations[lvl] += @intCast(n_chunks);
                        session.counters.cache_updates[lvl] += @intCast(n_chunks);

                        allocator.free(prev_buf);
                        prev_buf = enc_out;
                        prev_dim = d_model;
                        prev_count = n_chunks;
                    }

                    try photon.ops.chunkerForward(
                        allocator,
                        try weights_ref.chunker(top_lvl),
                        prev_buf,
                        n_meta,
                        cfg.chunk_sizes[top_lvl],
                        d_model,
                        d_model,
                        cfg.norm_eps,
                        a_top[cursor * d_model .. (cursor + n_meta) * d_model],
                    );
                    session.counters.chunker_invocations[top_lvl] += @intCast(n_meta);
                    session.counters.chunker_prefill_invocations[top_lvl] += @intCast(n_meta);
                    cursor += n_meta;
                },
                .image => |im| {
                    var vis_out = try encodeImageSegmentCpu(allocator, vw, segments[im.segment_idx].image);
                    defer vis_out.deinit();
                    const vis_s = try vis_out.asSliceConst(f32);
                    @memcpy(a_top[cursor * d_model .. (cursor + im.visual_tokens) * d_model], vis_s);
                    cursor += im.visual_tokens;
                },
            }
        }
        std.debug.assert(cursor == m_top);

        const top_out = try allocator.alloc(f32, m_top * d_model);
        enc_outputs[top_lvl] = top_out;
        try generation.prefill.cachedTransformerStackForward(
            allocator,
            cfg,
            try weights_ref.encoder(top_lvl),
            &session.enc_kv[top_lvl],
            a_top,
            m_top,
            top_out,
        );
        session.counters.encoder_invocations[top_lvl] += @intCast(m_top);
        session.counters.enc_prefill_invocations[top_lvl] += @intCast(m_top);
        session.counters.cache_updates[top_lvl] += @intCast(m_top);

        // Encode any partial trailing text (< B) through lower levels to populate open states
        const tail_toks = plan.tail_open_tokens;
        const tail_q1 = tail_toks.len / c1;
        const r1 = tail_toks.len % c1;
        session.open_tokens_len = r1;
        if (r1 > 0) {
            @memcpy(session.open_tokens[0..r1], tail_toks[tail_q1 * c1 ..]);
        }
        if (tail_q1 > 0) {
            var prev_buf: []f32 = try allocator.alloc(f32, tail_q1 * c1 * cfg.d_0_enc);
            defer allocator.free(prev_buf);
            try photon.ops.embedLookup(tail_toks[0 .. tail_q1 * c1], enc_emb_table, cfg.vocab_size, cfg.d_0_enc, prev_buf);
            var prev_dim = cfg.d_0_enc;
            var prev_count = tail_q1 * c1;
            for (0..top_lvl) |lvl| {
                const c_l = cfg.chunk_sizes[lvl];
                const n_chunks = prev_count / c_l;
                if (n_chunks == 0) break;
                const agg = try allocator.alloc(f32, n_chunks * d_model);
                defer allocator.free(agg);
                try photon.ops.chunkerForward(
                    allocator,
                    try weights_ref.chunker(lvl),
                    prev_buf[0 .. n_chunks * c_l * prev_dim],
                    n_chunks,
                    c_l,
                    prev_dim,
                    d_model,
                    cfg.norm_eps,
                    agg,
                );
                const enc_out = try allocator.alloc(f32, n_chunks * d_model);
                errdefer allocator.free(enc_out);
                try generation.prefill.cachedTransformerStackForward(
                    allocator,
                    cfg,
                    try weights_ref.encoder(lvl),
                    &session.enc_kv[lvl],
                    agg,
                    n_chunks,
                    enc_out,
                );
                const open_next = n_chunks % cfg.chunk_sizes[lvl + 1];
                session.open_enc_counts[lvl + 1] = open_next;
                if (open_next > 0) {
                    const start_off = (n_chunks - open_next) * d_model;
                    @memcpy(session.open_enc_states[lvl + 1][0 .. open_next * d_model], enc_out[start_off .. start_off + open_next * d_model]);
                }
                allocator.free(prev_buf);
                prev_buf = enc_out;
                prev_dim = d_model;
                prev_count = n_chunks;
            }
        }
    }

    // 2. Open-chunk top-down decoder initialization (l = L .. 1)
    if (plan.q_counts[num_levels] == 0) {
        if (weights_ref.startLatent()) |sl| {
            const sl_slice = try sl.asSliceConst(f32);
            @memcpy(session.active_rec_state[top_lvl], sl_slice);
        } else {
            @memset(session.active_rec_state[top_lvl], 0.0);
        }
    } else {
        const last_top_off = (plan.q_counts[num_levels] - 1) * d_model;
        @memcpy(session.active_rec_state[top_lvl], enc_outputs[top_lvl][last_top_off .. last_top_off + d_model]);
    }

    const dec_emb_table = try weights_ref.decEmbed().asSliceConst(f32);
    const lm_head_w = try weights_ref.lmHead().asSliceConst(f32);

    var lvl_rev: usize = num_levels;
    while (lvl_rev > 0) {
        lvl_rev -= 1;
        const lvl = lvl_rev;
        const r_l = cfg.prefix_lens[lvl];
        const d_dec = cfg.decoderDimAt(lvl);
        const open_len = plan.r_counts[lvl];
        const local_len = r_l + open_len;

        try photon.ops.converterForward(
            weights_ref.converter(lvl),
            session.active_rec_state[lvl],
            1,
            d_model,
            r_l,
            d_dec,
            session.active_conv_prefix[lvl],
        );
        session.counters.converter_invocations[lvl] += 1;

        const local_in = try allocator.alloc(f32, local_len * d_dec);
        defer allocator.free(local_in);
        const local_out = try allocator.alloc(f32, local_len * d_dec);
        defer allocator.free(local_out);

        @memcpy(local_in[0 .. r_l * d_dec], session.active_conv_prefix[lvl]);
        if (open_len > 0) {
            if (lvl == 0) {
                try photon.ops.embedLookup(
                    session.open_tokens[0..open_len],
                    dec_emb_table,
                    cfg.vocab_size,
                    d_0_dec,
                    local_in[r_l * d_dec ..],
                );
            } else {
                @memcpy(
                    local_in[r_l * d_dec ..],
                    session.open_enc_states[lvl][0 .. open_len * d_dec],
                );
            }
        }

        try generation.prefill.cachedTransformerStackForward(
            allocator,
            cfg,
            weights_ref.decoder(lvl),
            &session.dec_kv[lvl],
            local_in,
            local_len,
            local_out,
        );
        session.counters.decoder_local_steps[lvl] += @intCast(local_len);

        const last_vec = local_out[(local_len - 1) * d_dec .. local_len * d_dec];
        if (lvl > 0) {
            @memcpy(session.active_rec_state[lvl - 1], last_vec);
        } else {
            @memcpy(session.active_token_rec, last_vec);
            photon.ops.lmHeadForward(last_vec, lm_head_w, 1, d_0_dec, cfg.vocab_size, session.last_logits);
        }
    }

    // 3. Mode-specific post-prefill transition for `.rec_gen`
    if (session.config.mode == .rec_gen) {
        if (num_levels == 1) {
            session.open_bottleneck_len = plan.r_counts[0];
            if (plan.r_counts[0] > 0) {
                try photon.ops.embedLookup(
                    session.open_tokens[0..plan.r_counts[0]],
                    enc_emb_table,
                    cfg.vocab_size,
                    cfg.d_0_enc,
                    session.open_bottleneck[0 .. plan.r_counts[0] * cfg.d_0_enc],
                );
            }
        } else {
            const r_top = plan.r_counts[top_lvl];
            session.open_bottleneck_len = r_top;
            if (r_top > 0) {
                @memcpy(
                    session.open_bottleneck[0 .. r_top * d_model],
                    session.open_enc_states[top_lvl][0 .. r_top * d_model],
                );
            }
        }

        if (!session.config.retain_encoder_for_multiturn) {
            _ = session.releaseLowerEncoders();
        }
    }

    session.counters.tokens_ingested = @intCast(plan.q_counts[0]);
    session.counters.tokens_prefilled = @intCast(plan.q_counts[0]);
    session.is_prefilled = true;

    return .{
        .visual_tokens_injected = plan.visual_tokens_total,
        .text_tokens_ingested = plan.text_tokens_total,
        .align_pad_tokens = plan.align_pad_tokens,
        .level1_stream_len = plan.q_counts[1],
        .vision_dispatches = 0,
    };
}

fn encodeImageSegmentCpu(
    allocator: std.mem.Allocator,
    vw: *const VisionWeights,
    img: ImageTiles,
) MultimodalError!core.HostTensor {
    if (img.tiles_nchw.desc.shape.rank == 4) {
        return vit_cpu.encodeTiles(allocator, vw, img.tiles_nchw);
    }
    return vit_cpu.encodeTile(allocator, vw, img.tiles_nchw);
}
