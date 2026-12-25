const std = @import("std");
const photon = @import("../photon/mod.zig");
const model = @import("../model/mod.zig");
const reference = @import("../reference/mod.zig");
const generation = @import("../generation/mod.zig");
const autograd = @import("autograd.zig");
const baseline = @import("baseline.zig");
const corpus = @import("corpus.zig");

const PhotonConfig = photon.PhotonConfig;
const PhotonWeights = photon.PhotonWeights;
const TransformerLayerWeights = photon.TransformerLayerWeights;
const LossConfig = photon.LossConfig;
const ParamGradSlice = autograd.ParamGradSlice;
const VanillaConfig = baseline.VanillaConfig;
const VanillaWeights = baseline.VanillaWeights;
const DeterministicRng = reference.DeterministicRng;
const Error = photon.Error;

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    const rc = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    if (rc != 0) return 0;
    const sec: u64 = @intCast(ts.sec);
    const nsec: u64 = @intCast(ts.nsec);
    return sec * 1_000_000_000 + nsec;
}

fn fillNormal(slice: []f32, rng: *DeterministicRng, std_dev: f32) void {
    for (slice) |*v| {
        v.* = rng.nextNormal(std_dev);
    }
}

fn initLayerWeightsForTraining(
    layer: *TransformerLayerWeights,
    d_model: usize,
    q_dim: usize,
    d_ff: usize,
    total_residual_layers: usize,
    rng: *DeterministicRng,
) Error!void {
    const scale_d: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(d_model)));
    const resid_denom: f32 = @sqrt(@as(f32, @floatFromInt(@max(total_residual_layers, 1) * 2)));
    const scale_o: f32 = (0.5 / @sqrt(@as(f32, @floatFromInt(q_dim)))) / resid_denom;
    const scale_down: f32 = (0.5 / @sqrt(@as(f32, @floatFromInt(d_ff)))) / resid_denom;

    @memset(try layer.attn_norm.asSliceMut(f32), 1.0);
    fillNormal(try layer.w_q.asSliceMut(f32), rng, scale_d);
    fillNormal(try layer.w_k.asSliceMut(f32), rng, scale_d);
    fillNormal(try layer.w_v.asSliceMut(f32), rng, scale_d);
    fillNormal(try layer.w_o.asSliceMut(f32), rng, scale_o);
    @memset(try layer.ffn_norm.asSliceMut(f32), 1.0);
    fillNormal(try layer.w_gate.asSliceMut(f32), rng, scale_d);
    fillNormal(try layer.w_up.asSliceMut(f32), rng, scale_d);
    fillNormal(try layer.w_down.asSliceMut(f32), rng, scale_down);
}

/// Initializes a PHOTON model with deterministic training-ready weights (RMSNorm=1,
/// non-zero `start_latent` per PHOTON_SPEC §3.5, scaled residual projections).
/// Tagged `is_synthetic_fixture = true` until trained by `trainPhoton`.
pub fn initTrainablePhotonWeights(
    allocator: std.mem.Allocator,
    cfg: PhotonConfig,
    seed: u64,
) Error!PhotonWeights {
    var w = try PhotonWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();
    w.is_synthetic_fixture = true;

    var rng = DeterministicRng.init(seed);

    fillNormal(try w.enc_embed.asSliceMut(f32), &rng, 0.05);
    fillNormal(try w.dec_embed.asSliceMut(f32), &rng, 0.05);
    fillNormal(try w.lm_head.asSliceMut(f32), &rng, 0.02);

    if (w.start_latent) |*sl| {
        const sl_slice = try sl.asSliceMut(f32);
        fillNormal(sl_slice, &rng, 0.05);
        var norm_sq: f32 = 0.0;
        for (sl_slice) |v| norm_sq += v * v;
        if (norm_sq == 0.0) sl_slice[0] = 0.05;
    }

    const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.d_model)));
    fillNormal(try w.indexer_w_q.asSliceMut(f32), &rng, idx_scale);
    fillNormal(try w.indexer_w_k.asSliceMut(f32), &rng, idx_scale);
    @memset(try w.indexer_w_head.asSliceMut(f32), 1.0 / @as(f32, @floatFromInt(cfg.lightning_indexer_heads)));

    const q_dim = cfg.n_heads * cfg.head_dim;

    for (w.levels, 0..) |*lvl_w, lvl| {
        const flat_in = cfg.chunk_sizes[lvl] * cfg.chunkerInputDim(lvl);
        const chunk_scale: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(flat_in)));
        switch (lvl_w.chunker) {
            .concat => {},
            .rmsnorm_linear => |*cw| {
                @memset(try cw.norm_weight.asSliceMut(f32), 1.0);
                fillNormal(try cw.proj_weight.asSliceMut(f32), &rng, chunk_scale);
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
            .pos_linear => |*cw| {
                fillNormal(try cw.pos_emb.asSliceMut(f32), &rng, 0.02);
                fillNormal(try cw.proj_weight.asSliceMut(f32), &rng, chunk_scale);
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
            .linear => |*cw| {
                fillNormal(try cw.proj_weight.asSliceMut(f32), &rng, chunk_scale);
                @memset(try cw.proj_bias.asSliceMut(f32), 0.0);
            },
        }

        const enc_layers = cfg.encLayersAt(lvl);
        for (lvl_w.encoder.layers) |*layer| {
            try initLayerWeightsForTraining(layer, cfg.d_model, q_dim, cfg.d_ff, enc_layers, &rng);
        }
        @memset(try lvl_w.encoder.final_norm.asSliceMut(f32), 1.0);

        const conv_scale: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(cfg.d_model)));
        fillNormal(try lvl_w.converter.weight.asSliceMut(f32), &rng, conv_scale);
        @memset(try lvl_w.converter.bias.asSliceMut(f32), 0.0);

        const dec_layers = cfg.decLayersAt(lvl);
        for (lvl_w.decoder.layers) |*layer| {
            try initLayerWeightsForTraining(layer, cfg.d_model, q_dim, cfg.d_ff, dec_layers, &rng);
        }
        @memset(try lvl_w.decoder.final_norm.asSliceMut(f32), 1.0);
    }

    return w;
}

/// Initializes a matched Vanilla Transformer with the exact same initialization scale recipe.
pub fn initTrainableVanillaWeights(
    allocator: std.mem.Allocator,
    cfg: VanillaConfig,
    seed: u64,
) Error!VanillaWeights {
    var w = try VanillaWeights.allocZeroed(allocator, cfg);
    errdefer w.deinit();

    var rng = DeterministicRng.init(seed);
    fillNormal(try w.token_embed.asSliceMut(f32), &rng, 0.05);
    fillNormal(try w.lm_head.asSliceMut(f32), &rng, 0.02);

    const q_dim = cfg.n_heads * cfg.head_dim;
    for (w.layers) |*layer| {
        try initLayerWeightsForTraining(layer, cfg.d_model, q_dim, cfg.d_ff, cfg.n_layers, &rng);
    }
    @memset(try w.final_norm.asSliceMut(f32), 1.0);

    return w;
}

// ---------------------------------------------------------------------------
// Decoupled AdamW Optimizer with Linear Warmup + Cosine LR Schedule
// ---------------------------------------------------------------------------

pub const AdamWConfig = struct {
    lr: f32 = 3e-3,
    min_lr: f32 = 3e-4,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.01,
    grad_clip_norm: f32 = 1.0,
    warmup_steps: usize = 30,
    total_steps: usize = 300,

    pub fn lrAtStep(self: *const AdamWConfig, step_1based: usize) f32 {
        if (self.warmup_steps > 0 and step_1based <= self.warmup_steps) {
            return self.lr * (@as(f32, @floatFromInt(step_1based)) / @as(f32, @floatFromInt(self.warmup_steps)));
        }
        if (self.total_steps <= self.warmup_steps) {
            return self.min_lr;
        }
        const decay_steps = self.total_steps - self.warmup_steps;
        const clamped = @min(step_1based - self.warmup_steps, decay_steps);
        const progress: f64 = @as(f64, @floatFromInt(clamped)) / @as(f64, @floatFromInt(decay_steps));
        const cosine: f64 = 0.5 * (1.0 + @cos(std.math.pi * progress));
        return @floatCast(@as(f64, @floatCast(self.min_lr)) + (@as(f64, @floatCast(self.lr)) - @as(f64, @floatCast(self.min_lr))) * cosine);
    }
};

pub const AdamW = struct {
    allocator: std.mem.Allocator,
    config: AdamWConfig,
    m: []f32,
    v: []f32,
    step_count: usize,

    pub fn init(allocator: std.mem.Allocator, pairs: []const ParamGradSlice, config: AdamWConfig) std.mem.Allocator.Error!AdamW {
        var total: usize = 0;
        for (pairs) |p| {
            std.debug.assert(p.param.len == p.grad.len);
            total += p.param.len;
        }
        const m = try allocator.alloc(f32, total);
        errdefer allocator.free(m);
        const v = try allocator.alloc(f32, total);
        errdefer allocator.free(v);
        @memset(m, 0.0);
        @memset(v, 0.0);

        return .{
            .allocator = allocator,
            .config = config,
            .m = m,
            .v = v,
            .step_count = 0,
        };
    }

    pub fn deinit(self: *AdamW) void {
        self.allocator.free(self.m);
        self.allocator.free(self.v);
    }

    const ADAMW_MAX_THREADS: usize = 16;
    const ADAMW_PAR_THRESHOLD: usize = 65_536;

    const StepParams = struct {
        lr: f32,
        b1: f32,
        b2: f32,
        one_minus_b1: f32,
        one_minus_b2: f32,
        inv_bc1: f32,
        inv_bc2: f32,
        decay_factor: f32,
        weight_decay: f32,
        eps: f32,
    };

    fn updateSliceSimd(
        param: []f32,
        grad: []const f32,
        m_slice: []f32,
        v_slice: []f32,
        apply_wd: bool,
        sp: StepParams,
    ) void {
        const V = 8;
        const VF = @Vector(V, f32);
        const vb1: VF = @splat(sp.b1);
        const vb2: VF = @splat(sp.b2);
        const v1mb1: VF = @splat(sp.one_minus_b1);
        const v1mb2: VF = @splat(sp.one_minus_b2);
        const vinv_bc1: VF = @splat(sp.inv_bc1);
        const vinv_bc2: VF = @splat(sp.inv_bc2);
        const vdecay: VF = @splat(sp.decay_factor);
        const vlr: VF = @splat(sp.lr);
        const veps: VF = @splat(sp.eps);

        const n = param.len;
        const vec_end = n - (n % V);
        var i: usize = 0;
        if (apply_wd) {
            while (i < vec_end) : (i += V) {
                const g: VF = grad[i..][0..V].*;
                const m_old: VF = m_slice[i..][0..V].*;
                const v_old: VF = v_slice[i..][0..V].*;
                const m_new = @mulAdd(VF, vb1, m_old, v1mb1 * g);
                const v_new = @mulAdd(VF, vb2, v_old, v1mb2 * (g * g));
                m_slice[i..][0..V].* = m_new;
                v_slice[i..][0..V].* = v_new;

                const m_hat = m_new * vinv_bc1;
                const v_hat = v_new * vinv_bc2;
                const w: VF = @as(VF, param[i..][0..V].*) * vdecay;
                param[i..][0..V].* = w - (vlr * m_hat) / (@sqrt(v_hat) + veps);
            }
        } else {
            while (i < vec_end) : (i += V) {
                const g: VF = grad[i..][0..V].*;
                const m_old: VF = m_slice[i..][0..V].*;
                const v_old: VF = v_slice[i..][0..V].*;
                const m_new = @mulAdd(VF, vb1, m_old, v1mb1 * g);
                const v_new = @mulAdd(VF, vb2, v_old, v1mb2 * (g * g));
                m_slice[i..][0..V].* = m_new;
                v_slice[i..][0..V].* = v_new;

                const m_hat = m_new * vinv_bc1;
                const v_hat = v_new * vinv_bc2;
                const w: VF = param[i..][0..V].*;
                param[i..][0..V].* = w - (vlr * m_hat) / (@sqrt(v_hat) + veps);
            }
        }

        while (i < n) : (i += 1) {
            const g = grad[i];
            const m_new = sp.b1 * m_slice[i] + sp.one_minus_b1 * g;
            const v_new = sp.b2 * v_slice[i] + sp.one_minus_b2 * g * g;
            m_slice[i] = m_new;
            v_slice[i] = v_new;

            const m_hat = m_new * sp.inv_bc1;
            const v_hat = v_new * sp.inv_bc2;
            var w = param[i];
            if (apply_wd) w *= sp.decay_factor;
            param[i] = w - sp.lr * m_hat / (@sqrt(v_hat) + sp.eps);
        }
    }

    fn stepFlatRange(
        pairs: []const ParamGradSlice,
        m_all: []f32,
        v_all: []f32,
        sp: StepParams,
        range_start: usize,
        range_end: usize,
    ) void {
        var offset: usize = 0;
        for (pairs) |p| {
            const next_off = offset + p.param.len;
            if (next_off <= range_start) {
                offset = next_off;
                continue;
            }
            if (offset >= range_end) break;

            const lo = if (range_start > offset) range_start - offset else 0;
            const hi = @min(p.param.len, range_end - offset);
            const apply_wd = p.decay and sp.weight_decay > 0.0;
            updateSliceSimd(
                p.param[lo..hi],
                p.grad[lo..hi],
                m_all[offset + lo .. offset + hi],
                v_all[offset + lo .. offset + hi],
                apply_wd,
                sp,
            );
            offset = next_off;
        }
    }

    /// Performs gradient clipping and one decoupled AdamW step (SIMD-vectorized & multi-threaded).
    /// Returns `(lr_used, pre_clip_grad_norm)`.
    pub fn step(self: *AdamW, pairs: []const ParamGradSlice) struct { lr: f32, grad_norm: f64 } {
        self.step_count += 1;
        const grad_norm = autograd.clipGrads(pairs, self.config.grad_clip_norm);
        const lr = self.config.lrAtStep(self.step_count);

        const b1 = self.config.beta1;
        const b2 = self.config.beta2;
        const t_f: f64 = @floatFromInt(self.step_count);
        const sp = StepParams{
            .lr = lr,
            .b1 = b1,
            .b2 = b2,
            .one_minus_b1 = 1.0 - b1,
            .one_minus_b2 = 1.0 - b2,
            .inv_bc1 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @floatCast(b1), t_f))),
            .inv_bc2 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @floatCast(b2), t_f))),
            .decay_factor = 1.0 - lr * self.config.weight_decay,
            .weight_decay = self.config.weight_decay,
            .eps = self.config.eps,
        };

        const total = self.m.len;
        const cpu_count: usize = std.Thread.getCpuCount() catch 1;
        const num_threads: usize = if (total >= ADAMW_PAR_THRESHOLD and cpu_count > 1)
            @min(cpu_count, @min(ADAMW_MAX_THREADS, total / 16_384))
        else
            1;

        if (num_threads <= 1) {
            stepFlatRange(pairs, self.m, self.v, sp, 0, total);
            return .{ .lr = lr, .grad_norm = grad_norm };
        }

        const Worker = struct {
            pairs: []const ParamGradSlice,
            m_all: []f32,
            v_all: []f32,
            sp: StepParams,
            range_start: usize,
            range_end: usize,

            fn run(ctx: @This()) void {
                stepFlatRange(ctx.pairs, ctx.m_all, ctx.v_all, ctx.sp, ctx.range_start, ctx.range_end);
            }
        };

        // Align chunk size to 8 floats for clean SIMD loops on every thread.
        const raw_chunk = (total + num_threads - 1) / num_threads;
        const chunk = (raw_chunk + 7) & ~@as(usize, 7);
        var handles: [ADAMW_MAX_THREADS]?std.Thread = @splat(null);
        for (1..num_threads) |t| {
            const rs = t * chunk;
            if (rs >= total) break;
            const re = @min(total, rs + chunk);
            const ctx = Worker{
                .pairs = pairs,
                .m_all = self.m,
                .v_all = self.v,
                .sp = sp,
                .range_start = rs,
                .range_end = re,
            };
            handles[t] = std.Thread.spawn(.{}, Worker.run, .{ctx}) catch blk: {
                Worker.run(ctx);
                break :blk null;
            };
        }
        stepFlatRange(pairs, self.m, self.v, sp, 0, @min(total, chunk));
        for (handles[1..num_threads]) |h| {
            if (h) |th| th.join();
        }

        return .{ .lr = lr, .grad_norm = grad_norm };
    }
};

// ---------------------------------------------------------------------------
// Token-Only Evaluation & Drift Measurement
// ---------------------------------------------------------------------------

pub const EvalMetrics = struct {
    /// Weighted mean next-token negative log-likelihood strictly over token targets.
    token_nll: f64,
    /// Strictly `exp(token_nll)` — NEVER includes `alpha * rec_loss` (PHOTON_SPEC §7.1).
    perplexity: f64,
    /// Mean recursive consistency cosine distance `L_rec` across evaluated windows (`0.0` for Vanilla/L=1).
    rec_loss: f64,
    total_targets: usize,
};

/// Evaluates PHOTON token-only NLL, PPL (`exp(token_nll)`), and `L_rec` across `windows`
/// using the canonical G1 reference `photon.loss.computeLoss`.
pub fn evalPhotonTokenNll(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    windows: []const []const u32,
    loss_cfg: LossConfig,
) Error!EvalMetrics {
    var total_nll: f64 = 0.0;
    var total_rec: f64 = 0.0;
    var total_targets: usize = 0;

    for (windows) |win| {
        const res = try photon.loss.computeLoss(allocator, weights, win, null, loss_cfg);
        const w_f: f64 = @floatFromInt(res.valid_token_targets);
        total_nll += @as(f64, @floatCast(res.token_nll)) * w_f;
        total_rec += @as(f64, @floatCast(res.rec_loss));
        total_targets += res.valid_token_targets;
    }

    if (total_targets == 0) {
        return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
    }
    const mean_nll = total_nll / @as(f64, @floatFromInt(total_targets));
    const mean_rec = total_rec / @as(f64, @floatFromInt(windows.len));
    return .{
        .token_nll = mean_nll,
        .perplexity = @exp(mean_nll),
        .rec_loss = mean_rec,
        .total_targets = total_targets,
    };
}

/// Evaluates Vanilla Transformer token-only NLL and PPL across the exact same `windows`.
pub fn evalVanillaTokenNll(
    allocator: std.mem.Allocator,
    weights: *const VanillaWeights,
    windows: []const []const u32,
) Error!EvalMetrics {
    var total_nll: f64 = 0.0;
    var total_targets: usize = 0;

    for (windows) |win| {
        const res = try baseline.vanillaEvalLoss(allocator, weights, win);
        const w_f: f64 = @floatFromInt(res.valid_token_targets);
        total_nll += @as(f64, @floatCast(res.token_nll)) * w_f;
        total_targets += res.valid_token_targets;
    }

    if (total_targets == 0) {
        return .{ .token_nll = 0.0, .perplexity = 1.0, .rec_loss = 0.0, .total_targets = 0 };
    }
    const mean_nll = total_nll / @as(f64, @floatFromInt(total_targets));
    return .{
        .token_nll = mean_nll,
        .perplexity = @exp(mean_nll),
        .rec_loss = 0.0,
        .total_targets = total_targets,
    };
}

// ---------------------------------------------------------------------------
// Training Loops (PHOTON & Matched Vanilla Transformer)
// ---------------------------------------------------------------------------

pub const TrainConfig = struct {
    steps: usize = 300,
    batch_size: usize = 8,
    seq_len: usize = 64,
    seed: u64 = 42,
    adamw: AdamWConfig = .{},
    loss_cfg: LossConfig = .{ .alpha = 0.0, .stop_grad_target = false },
};

pub const TrainSummary = struct {
    steps_run: usize,
    tokens_processed: u64,
    elapsed_ns: u64,
    initial_step_nll: f64,
    final_step_nll: f64,
    train_eval: EvalMetrics,
    val_eval: EvalMetrics,
};

/// Trains `weights` in-place using deterministic mini-batch window sampling and decoupled AdamW.
/// Marks `weights.is_synthetic_fixture = false` once at least one gradient update has been applied.
pub fn trainPhoton(
    allocator: std.mem.Allocator,
    weights: *PhotonWeights,
    train_tokens: []const u32,
    train_eval_windows: []const []const u32,
    val_eval_windows: []const []const u32,
    cfg: TrainConfig,
) Error!TrainSummary {
    var grads = try PhotonWeights.allocZeroed(allocator, weights.config);
    defer grads.deinit();

    const pairs = try autograd.collectPhotonParamGrads(allocator, weights, &grads);
    defer allocator.free(pairs);

    var adamw_cfg = cfg.adamw;
    adamw_cfg.total_steps = cfg.steps;
    var opt = try AdamW.init(allocator, pairs, adamw_cfg);
    defer opt.deinit();

    var rng = DeterministicRng.init(cfg.seed);
    const inv_batch: f32 = 1.0 / @as(f32, @floatFromInt(cfg.batch_size));

    const start_ns = nowNs();
    var initial_step_nll: f64 = 0.0;
    var final_step_nll: f64 = 0.0;
    var tokens_processed: u64 = 0;

    for (0..cfg.steps) |s| {
        autograd.zeroGrads(pairs);
        var batch_nll_sum: f64 = 0.0;

        for (0..cfg.batch_size) |_| {
            const win = corpus.sampleWindow(train_tokens, cfg.seq_len, &rng);
            const res = try autograd.photonForwardBackward(
                allocator,
                weights,
                &grads,
                win,
                null,
                cfg.loss_cfg,
                inv_batch,
            );
            batch_nll_sum += @as(f64, @floatCast(res.token_nll));
            tokens_processed += @intCast(res.valid_token_targets);
        }

        _ = opt.step(pairs);
        const step_nll = batch_nll_sum / @as(f64, @floatFromInt(cfg.batch_size));
        if (s == 0) initial_step_nll = step_nll;
        final_step_nll = step_nll;
    }

    if (cfg.steps > 0) {
        weights.is_synthetic_fixture = false;
    }
    const elapsed_ns = nowNs() -| start_ns;

    const train_eval = try evalPhotonTokenNll(allocator, weights, train_eval_windows, cfg.loss_cfg);
    const val_eval = try evalPhotonTokenNll(allocator, weights, val_eval_windows, cfg.loss_cfg);

    return .{
        .steps_run = cfg.steps,
        .tokens_processed = tokens_processed,
        .elapsed_ns = elapsed_ns,
        .initial_step_nll = initial_step_nll,
        .final_step_nll = final_step_nll,
        .train_eval = train_eval,
        .val_eval = val_eval,
    };
}

/// Trains a matched Vanilla Transformer using the exact same window sampler, token count, and AdamW schedule.
pub fn trainVanilla(
    allocator: std.mem.Allocator,
    weights: *VanillaWeights,
    train_tokens: []const u32,
    train_eval_windows: []const []const u32,
    val_eval_windows: []const []const u32,
    cfg: TrainConfig,
) Error!TrainSummary {
    var grads = try VanillaWeights.allocZeroed(allocator, weights.config);
    defer grads.deinit();

    const pairs = try baseline.collectVanillaParamGrads(allocator, weights, &grads);
    defer allocator.free(pairs);

    var adamw_cfg = cfg.adamw;
    adamw_cfg.total_steps = cfg.steps;
    var opt = try AdamW.init(allocator, pairs, adamw_cfg);
    defer opt.deinit();

    var rng = DeterministicRng.init(cfg.seed);
    const inv_batch: f32 = 1.0 / @as(f32, @floatFromInt(cfg.batch_size));

    const start_ns = nowNs();
    var initial_step_nll: f64 = 0.0;
    var final_step_nll: f64 = 0.0;
    var tokens_processed: u64 = 0;

    for (0..cfg.steps) |s| {
        autograd.zeroGrads(pairs);
        var batch_nll_sum: f64 = 0.0;

        for (0..cfg.batch_size) |_| {
            const win = corpus.sampleWindow(train_tokens, cfg.seq_len, &rng);
            const res = try baseline.vanillaForwardBackward(
                allocator,
                weights,
                &grads,
                win,
                inv_batch,
            );
            batch_nll_sum += @as(f64, @floatCast(res.token_nll));
            tokens_processed += @intCast(res.valid_token_targets);
        }

        _ = opt.step(pairs);
        const step_nll = batch_nll_sum / @as(f64, @floatFromInt(cfg.batch_size));
        if (s == 0) initial_step_nll = step_nll;
        final_step_nll = step_nll;
    }

    const elapsed_ns = nowNs() -| start_ns;
    const train_eval = try evalVanillaTokenNll(allocator, weights, train_eval_windows);
    const val_eval = try evalVanillaTokenNll(allocator, weights, val_eval_windows);

    return .{
        .steps_run = cfg.steps,
        .tokens_processed = tokens_processed,
        .elapsed_ns = elapsed_ns,
        .initial_step_nll = initial_step_nll,
        .final_step_nll = final_step_nll,
        .train_eval = train_eval,
        .val_eval = val_eval,
    };
}

// ---------------------------------------------------------------------------
// Checkpoint Export (RFRT, is_synthetic_fixture = false) & Text Generation
// ---------------------------------------------------------------------------

pub const ExportedCheckpoint = struct {
    allocator: std.mem.Allocator,
    bytes: []align(model.PAYLOAD_ALIGNMENT) u8,
    sha256: [model.SHA256_SIZE]u8,
    total_params: u64,

    pub fn deinit(self: *ExportedCheckpoint) void {
        self.allocator.free(self.bytes);
    }
};

/// Serializes trained PHOTON weights to an RFRT checkpoint (`is_synthetic_fixture = false`),
/// validates the emitted binary via `CheckpointReader`, and returns the verified buffer + SHA-256.
pub fn exportLearnedCheckpointBytes(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    provenance_seed: u64,
    max_seq_len: u32,
) generation.weights_io.Error!ExportedCheckpoint {
    const bytes = try generation.saveWeightsToBytes(allocator, weights, .{
        .provenance_seed = provenance_seed,
        .max_seq_len = max_seq_len,
    });
    errdefer allocator.free(bytes);

    var reader = try model.CheckpointReader.openBorrowed(allocator, bytes);
    defer reader.deinit();

    return .{
        .allocator = allocator,
        .bytes = bytes,
        .sha256 = reader.sha256(),
        .total_params = reader.totalParameters(),
    };
}

/// Runs PHOTON `HierGen` or `RecGen` from a UTF-8 prompt string and returns the decoded completion string.
pub fn generateTextPhoton(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    mode: generation.GenerationMode,
    prompt_text: []const u8,
    max_new_tokens: usize,
    sampling: generation.SamplingConfig,
) (generation.Error || model.TokenizerError)![]u8 {
    const prompt_ids = try corpus.encodeText(allocator, prompt_text);
    defer allocator.free(prompt_ids);

    var sess = try generation.GenerationSession.init(allocator, weights, .{
        .mode = mode,
        .max_context_tokens = prompt_ids.len + max_new_tokens + 8,
        .sampling = sampling,
        .eos_token_id = model.ByteTokenizer.EOS_ID,
    });
    defer sess.deinit();

    try generation.runPrefill(&sess, prompt_ids);
    var res = try generation.generate(allocator, &sess, .{ .max_new_tokens = max_new_tokens });
    defer res.deinit();

    return corpus.decodeTokens(allocator, res.tokens);
}

/// Runs matched Vanilla Transformer generation from a UTF-8 prompt string and returns the decoded completion string.
pub fn generateTextVanilla(
    allocator: std.mem.Allocator,
    weights: *const VanillaWeights,
    prompt_text: []const u8,
    max_new_tokens: usize,
    sampling: generation.SamplingConfig,
) (Error || generation.SamplerError || model.TokenizerError)![]u8 {
    const prompt_ids = try corpus.encodeText(allocator, prompt_text);
    defer allocator.free(prompt_ids);

    const emitted = try baseline.vanillaGenerate(
        allocator,
        weights,
        prompt_ids,
        max_new_tokens,
        sampling,
        model.ByteTokenizer.EOS_ID,
    );
    defer allocator.free(emitted);

    return corpus.decodeTokens(allocator, emitted);
}

/// Aggregates `generation.measureRolloutDrift` across multiple UTF-8 prompts under identical greedy decoding.
pub fn evalMultiPromptDrift(
    allocator: std.mem.Allocator,
    weights: *const PhotonWeights,
    prompts: []const []const u8,
    ref_mode: generation.GenerationMode,
    cmp_mode: generation.GenerationMode,
    gen_steps: usize,
) generation.Error!generation.DriftMetrics {
    if (prompts.len == 0 or gen_steps == 0) {
        return .{
            .steps = 0,
            .max_logit_abs_diff = 0.0,
            .mean_logit_abs_diff = 0.0,
            .mean_kl_divergence = 0.0,
            .max_kl_divergence = 0.0,
            .mean_rec_cosine_similarity = 1.0,
            .min_rec_cosine_similarity = 1.0,
            .mean_rec_cosine_distance = 0.0,
            .token_agreement_rate = 1.0,
            .matching_tokens = 0,
            .first_token_divergence_step = null,
        };
    }

    var total_steps: usize = 0;
    var max_logit_diff: f32 = 0.0;
    var sum_mean_logit_diff: f64 = 0.0;
    var sum_mean_kl: f64 = 0.0;
    var max_kl: f64 = 0.0;
    var sum_mean_cos: f64 = 0.0;
    var min_cos: f64 = std.math.inf(f64);
    var total_matching: usize = 0;
    var earliest_div: ?usize = null;

    for (prompts) |p_txt| {
        const prompt_ids = try corpus.encodeText(allocator, p_txt);
        defer allocator.free(prompt_ids);

        const dm = try generation.measureRolloutDrift(
            allocator,
            weights,
            prompt_ids,
            ref_mode,
            cmp_mode,
            gen_steps,
            .{ .mode = .greedy },
        );

        total_steps += dm.steps;
        if (dm.max_logit_abs_diff > max_logit_diff) max_logit_diff = dm.max_logit_abs_diff;
        sum_mean_logit_diff += @as(f64, @floatCast(dm.mean_logit_abs_diff));
        sum_mean_kl += dm.mean_kl_divergence;
        if (dm.max_kl_divergence > max_kl) max_kl = dm.max_kl_divergence;
        sum_mean_cos += dm.mean_rec_cosine_similarity;
        if (dm.min_rec_cosine_similarity < min_cos) min_cos = dm.min_rec_cosine_similarity;
        total_matching += dm.matching_tokens;
        if (dm.first_token_divergence_step) |step_idx| {
            if (earliest_div == null or step_idx < earliest_div.?) {
                earliest_div = step_idx;
            }
        }
    }

    const n_p: f64 = @floatFromInt(prompts.len);
    const mean_cos = sum_mean_cos / n_p;
    return .{
        .steps = total_steps,
        .max_logit_abs_diff = max_logit_diff,
        .mean_logit_abs_diff = @floatCast(sum_mean_logit_diff / n_p),
        .mean_kl_divergence = sum_mean_kl / n_p,
        .max_kl_divergence = max_kl,
        .mean_rec_cosine_similarity = mean_cos,
        .min_rec_cosine_similarity = min_cos,
        .mean_rec_cosine_distance = 1.0 - mean_cos,
        .token_agreement_rate = @as(f64, @floatFromInt(total_matching)) / @as(f64, @floatFromInt(total_steps)),
        .matching_tokens = total_matching,
        .first_token_divergence_step = earliest_div,
    };
}
