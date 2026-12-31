const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const generation = @import("../generation/mod.zig");
const config_mod = @import("config.zig");
const hint8_mod = @import("hint8.zig");
const weights_mod = @import("weights.zig");
const kernels_mod = @import("metal_kernels.zig");
const dspark_mod = @import("dspark.zig");
const dflash2_mod = @import("dflash2.zig");
const vision_mod = @import("vision.zig");
const vision_io = @import("../vision/mod.zig");

const Device = metal.Device;
const Buffer = metal.Buffer;
const BytesBinding = metal.BytesBinding;
const Inkling2Config = config_mod.Inkling2Config;
const Inkling2MetalWeights = weights_mod.Inkling2MetalWeights;
const TensorRef = weights_mod.TensorRef;
const Inkling2KernelLib = kernels_mod.Inkling2KernelLib;
const DSparkSession = dspark_mod.DSparkSession;
const DFlash2Session = dflash2_mod.DFlash2Session;

const session_module = @This();
pub const MAX_ATTN_RES_BLOCKS: usize = 8;
pub const MAX_BANK_SLOTS: usize = 8;
pub const INITIAL_BATCH_CHUNK: usize = 256;
pub const MID_BATCH_CHUNK: usize = 1024;
pub const LARGE_BATCH_CHUNK: usize = 4096;
pub const MAX_BATCH_CHUNK: usize = 8192;
pub const MAX_VERIFY_TOKENS: usize = 32;
pub const MAX_SUFFIX_DRAFT_TOKENS: usize = 15;
pub const MAX_TOPK: usize = 64;
pub const MAX_BATCH_SLOTS: usize = 8;
pub const MAX_SPEC_BATCH_SLOTS: usize = MAX_BATCH_SLOTS;
pub const MAX_SPEC_BATCH_TOTAL_TOKENS: usize = 16;
pub const MAX_SPEC_BATCH_SLOT_K: usize = 7;
pub const BatchSlotId = u8;
const MAX_PREFILL_POS_SLOTS: usize = 256;
const MAX_SPLIT_K: usize = 32;
const MAX_PREFIX_CHECKPOINTS: usize = 32;

pub const BatchPrefillResult = struct {
    cached_prompt_tokens: usize,
    first_token: u32,
    finished_eos: bool,
    prefill_ns: u64,
};

pub const BatchStepResult = struct {
    tokens: [MAX_VERIFY_TOKENS]u32 = undefined,
    count: usize = 0,
    finished_eos: bool = false,
    finished_length: bool = false,
    spec_proposed: usize = 0,
    spec_accepted: usize = 0,
};

pub const DraftMode = enum {
    none,
    dspark,
    dflash2,
    suffix,
    auto, // SuffixDecoding cascade -> DFlash2 / DSpark fallback

    pub fn parse(s: []const u8) ?DraftMode {
        if (std.mem.eql(u8, s, "none") or std.mem.eql(u8, s, "off")) return .none;
        if (std.mem.eql(u8, s, "dspark") or std.mem.eql(u8, s, "mtp")) return .dspark;
        if (std.mem.eql(u8, s, "dflash2") or std.mem.eql(u8, s, "dflash")) return .dflash2;
        if (std.mem.eql(u8, s, "suffix")) return .suffix;
        if (std.mem.eql(u8, s, "auto")) return .auto;
        return null;
    }

    pub fn name(self: DraftMode) []const u8 {
        return switch (self) {
            .none => "none",
            .dspark => "dspark",
            .dflash2 => "dflash2",
            .suffix => "suffix",
            .auto => "auto",
        };
    }
};

pub const SessionStats = struct {
    prompt_tokens: usize = 0,
    cached_prompt_tokens: usize = 0,
    generated_tokens: usize = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    spec_steps: usize = 0,
    spec_proposed: usize = 0,
    spec_accepted: usize = 0,
    dflash2_proposed: usize = 0,
    dflash2_accepted: usize = 0,
    dspark_proposed: usize = 0,
    dspark_accepted: usize = 0,
    suffix_proposed: usize = 0,
    suffix_accepted: usize = 0,

    pub fn prefillTokPerSec(self: SessionStats) f64 {
        if (self.prefill_ns == 0) return 0.0;
        const computed = self.prompt_tokens -| self.cached_prompt_tokens;
        const n = if (computed > 0) computed else self.prompt_tokens;
        return @as(f64, @floatFromInt(n)) / (@as(f64, @floatFromInt(self.prefill_ns)) / 1e9);
    }

    pub fn decodeTokPerSec(self: SessionStats) f64 {
        if (self.decode_ns == 0) return 0.0;
        return @as(f64, @floatFromInt(self.generated_tokens)) / (@as(f64, @floatFromInt(self.decode_ns)) / 1e9);
    }

    pub fn acceptanceRate(self: SessionStats) f64 {
        if (self.spec_proposed == 0) return 0.0;
        return @as(f64, @floatFromInt(self.spec_accepted)) / @as(f64, @floatFromInt(self.spec_proposed));
    }
};

pub const GenerateOptions = struct {
    max_new_tokens: usize = 256,
    sampling: generation.SamplingConfig = .{},
    draft_mode: DraftMode = .auto,
    stop_tokens: []const u32 = &.{},
    ignore_eos: bool = false,
    min_tokens: usize = 0,
    use_prefix_cache: bool = true,
    image_hash: u64 = 0,
};

const BatchSlotState = struct {
    in_use: bool = false,
    pos: usize = 0,
    generated_tokens: usize = 0,
    next_tok: u32 = 0,
    sconv_needs_zero: bool = true,
    opts: GenerateOptions = .{},
    stop_tokens_copy: [32]u32 = @splat(0),
    stop_tokens_len: usize = 0,
    sampler: ?generation.Sampler = null,
    penalties: generation.TokenPenaltyState = .{},
    prompt_len: usize = 0,
    want_dspark: bool = false,
    want_dflash2: bool = false,
    finished: bool = false,
    pending_conv_rollback: i32 = -1,
    pending_dspark_row_off: usize = 0,
    pending_dspark_m: usize = 0,
    pending_dspark_start_pos: usize = 0,
};

const UnembedMode = union(enum) {
    none,
    logits,
    greedy_argmax,
    topk_sumexp: struct {
        top_k: u32,
        inv_temp: f32,
    },
};

const MAX_VERIFY_CB_CACHE: usize = 8;
const MAX_BATCH_SPEC_CB_CACHE: usize = 4;

const DecodeCbKey = struct {
    sliding_splits: u32,
    global_splits: u32,
    unembed_tag: std.meta.Tag(UnembedMode),
    capture_taps: bool,
};

const BatchCbKey = struct {
    m: u32,
    sliding_splits: u32,
    global_splits: u32,
    unembed_tag: std.meta.Tag(UnembedMode),
};

const VerifyCbKey = struct {
    m: u32,
    sliding_splits: u32,
    global_splits: u32,
    conv_rollback_idx: i32,
    unembed_tag: std.meta.Tag(UnembedMode),
    capture_taps: bool,
    slot_idx: u8,
    topk_k: u16 = 0,
    inv_temp_bits: u32 = 0,

    fn eql(a: VerifyCbKey, b: VerifyCbKey) bool {
        return a.m == b.m and a.sliding_splits == b.sliding_splits and
            a.global_splits == b.global_splits and a.conv_rollback_idx == b.conv_rollback_idx and
            a.unembed_tag == b.unembed_tag and a.capture_taps == b.capture_taps and
            a.slot_idx == b.slot_idx and a.topk_k == b.topk_k and
            a.inv_temp_bits == b.inv_temp_bits;
    }
};

const CachedVerifyCb = struct {
    key: ?VerifyCbKey = null,
    cb: ?metal.CommandBuffer = null,
    last_use: u64 = 0,
};

const BatchSpecCbKey = struct {
    num_slots: u8,
    m_total: u32,
    sliding_splits: u32,
    global_splits: u32,
    capture_taps: bool,
    unembed_tag: std.meta.Tag(UnembedMode) = .greedy_argmax,
    topk_k: u16 = 0,
    inv_temp_bits: u32 = 0,

    fn eql(a: BatchSpecCbKey, b: BatchSpecCbKey) bool {
        return a.num_slots == b.num_slots and a.m_total == b.m_total and
            a.sliding_splits == b.sliding_splits and a.global_splits == b.global_splits and
            a.capture_taps == b.capture_taps and a.unembed_tag == b.unembed_tag and
            a.topk_k == b.topk_k and a.inv_temp_bits == b.inv_temp_bits;
    }
};

const CachedBatchSpecCb = struct {
    key: ?BatchSpecCbKey = null,
    cb: ?metal.CommandBuffer = null,
    last_use: u64 = 0,
};

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.UPTIME_RAW, &ts) != 0) return 0;
    const sec: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const nsec: u64 = if (ts.nsec > 0) @intCast(ts.nsec) else 0;
    return sec * 1_000_000_000 + nsec;
}

const INKLING_SPECIAL_START = config_mod.OutputTokenMask.first;
const INKLING_SPECIAL_END = config_mod.OutputTokenMask.end;
const SUPPRESSED_LOGIT_VAL = config_mod.OutputTokenMask.suppressed_logit;

/// Returns `true` for Inkling-2 special tokens that must never be emitted by the assistant
/// (all `<|unused*|>`, `<|endoftext|>`, `<|begin_of_text|>`, user/system/tool headers, image/xml
/// markers). Keeps the 8 valid assistant response tokens (`<|message_model|>`, `<|content_text|>`,
/// `<|content_model_end_sampling|>`, `<|content_thinking|>`, `<|end_message|>`,
/// `<|content_tool_error|>`, `<|content_invoke_tool_json|>`, `<|content_invoke_tool_text|>`).
pub const isForbiddenOutputSpecial = config_mod.OutputTokenMask.isForbidden;

/// Masks forbidden Inkling-2 special tokens in a single target logit row using finite `-1e4`
/// (`exp(-1e4) == 0.0` in IEEE-754 f64, avoiding `NonFiniteLogits` in downstream samplers).
pub fn suppressForbiddenLogitsRow(row: []f32) void {
    if (row.len <= INKLING_SPECIAL_START) return;
    const end = @min(row.len, @as(usize, INKLING_SPECIAL_END));
    var id: u32 = INKLING_SPECIAL_START;
    while (id < end) : (id += 1) {
        if (isForbiddenOutputSpecial(id)) {
            row[id] = SUPPRESSED_LOGIT_VAL;
        }
    }
}

/// Masks forbidden Inkling-2 special tokens across `m` rows of GPU `logits`, `topk`, and `sum_exp`
/// in O(60 * m) nanoseconds while keeping `topk_sum_exp` exact for Leviathan verification.
pub fn suppressForbiddenTopkSumExpRows(
    all_logits: []f32,
    topk_ids: []u32,
    topk_vals: []f32,
    topk_sum_exp: []f32,
    top_k: usize,
    vocab_size: usize,
    m: usize,
    inv_temp: f32,
) void {
    if (vocab_size <= INKLING_SPECIAL_START or top_k == 0) return;
    const end = @min(vocab_size, @as(usize, INKLING_SPECIAL_END));
    const inv_t: f64 = @floatCast(inv_temp);
    for (0..m) |r| {
        const row = all_logits[r * vocab_size .. (r + 1) * vocab_size];
        const t_ids = topk_ids[r * top_k .. (r + 1) * top_k];
        const t_vals = topk_vals[r * top_k .. (r + 1) * top_k];
        const max_v = t_vals[0];
        const sum_e = topk_sum_exp[r];
        const valid_stats = std.math.isFinite(max_v) and std.math.isFinite(sum_e) and sum_e > 0.0;
        var removed_exp: f64 = 0.0;

        var id: u32 = INKLING_SPECIAL_START;
        while (id < end) : (id += 1) {
            if (!isForbiddenOutputSpecial(id)) continue;
            const lv = row[id];
            if (lv == SUPPRESSED_LOGIT_VAL) continue;
            if (valid_stats and std.math.isFinite(lv)) {
                removed_exp += @exp((@as(f64, @floatCast(lv)) - @as(f64, @floatCast(max_v))) * inv_t);
            }
            row[id] = SUPPRESSED_LOGIT_VAL;
        }

        if (isForbiddenOutputSpecial(t_ids[0])) {
            // Force exact fallback recomputation on the masked dense row.
            topk_sum_exp[r] = 0.0;
            for (0..top_k) |j| {
                if (isForbiddenOutputSpecial(t_ids[j])) {
                    t_vals[j] = SUPPRESSED_LOGIT_VAL;
                }
            }
        } else {
            for (0..top_k) |j| {
                if (isForbiddenOutputSpecial(t_ids[j])) {
                    t_vals[j] = SUPPRESSED_LOGIT_VAL;
                }
            }
            if (valid_stats and removed_exp > 0.0) {
                const adj = @as(f64, @floatCast(sum_e)) - removed_exp;
                topk_sum_exp[r] = if (adj > 1e-12) @floatCast(adj) else 0.0;
            }
        }
    }
}

fn verifyGreedyFromArgmax(
    draft_tokens: []const u32,
    argmax_ids: []const u32,
    argmax_flags: ?[]const u32,
) generation.speculative.SpeculativeError!generation.speculative.VerifyOutcome {
    const k = draft_tokens.len;
    if (argmax_ids.len != k + 1) return error.LogitsShapeMismatch;
    if (argmax_flags) |flags| {
        if (flags.len != k + 1) return error.LogitsShapeMismatch;
    }
    for (0..k) |i| {
        if (argmax_flags) |flags| {
            if ((flags[i] & 1) != 0) return error.NonFiniteLogits;
        }
        const target_tok = argmax_ids[i];
        if (draft_tokens[i] != target_tok) {
            return .{
                .accepted_count = i,
                .next_token = target_tok,
                .all_accepted = false,
            };
        }
    }
    if (argmax_flags) |flags| {
        if ((flags[k] & 1) != 0) return error.NonFiniteLogits;
    }
    return .{
        .accepted_count = k,
        .next_token = argmax_ids[k],
        .all_accepted = true,
    };
}

fn proposeSuffixCascade(
    suf: *generation.AdaptiveSuffixDrafter,
    max_draft_override: ?usize,
    min_expected_accept: f32,
    is_stochastic: bool,
) generation.SuffixProposal {
    const capped_override: ?usize = if (max_draft_override) |ov|
        @min(ov, MAX_SUFFIX_DRAFT_TOKENS)
    else
        MAX_SUFFIX_DRAFT_TOKENS;
    var out = suf.propose(capped_override);
    if (out.len == 0) return out;

    const neural_active = (min_expected_accept >= 1.5);
    // Greedy Suffix has 0 ms draft cost and up to K=15; allow confident 8-tok (or 6-tok x2+) verbatim
    // matches on greedy while keeping stochastic strict (since Suffix is 1-hot vs DFlash2 sparse dist).
    const strong_verbatim = (out.match_len >= 12) or
        (out.match_len >= 10 and out.match_count >= 2) or
        (!is_stochastic and out.confidence >= 0.65 and min_expected_accept < 3.8 and
            (out.match_len >= 8 or (out.match_len >= 6 and out.match_count >= 3))) or
        (!neural_active and out.match_len >= 8) or
        (!neural_active and out.match_len >= 6 and out.match_count >= 2);
    if (out.warm_cursor_hit or strong_verbatim) {
        return out;
    }

    const eff_min: f32 = if (min_expected_accept <= 0.0) 2.5 else min_expected_accept;
    const defer_weak_cold = (eff_min > 1.25 and out.match_len < 5 and out.match_count < 2);
    const defer_hot_neural = (min_expected_accept >= 3.8);
    if (neural_active and out.confidence < 0.45 and out.match_len < 10) {
        out.len = 0;
        return out;
    }
    if (neural_active and out.match_len < 10 and out.len > 8) {
        out.len = 8;
    }
    const cold_discount: f32 = if (out.match_count <= 1 and out.match_len < 6)
        0.72
    else if (out.match_len <= 3)
        0.80
    else
        1.0;
    const expected_acc = @as(f32, @floatFromInt(out.len)) * out.confidence * cold_discount;
    if (defer_weak_cold or defer_hot_neural or (expected_acc < eff_min and out.match_len < 6)) {
        out.len = 0;
    }
    return out;
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn nextPow2(v: usize) usize {
    if (v <= 1) return 1;
    return std.math.ceilPowerOfTwo(usize, v) catch v;
}

const ArenaPlanner = struct {
    offset: usize = 0,

    fn alloc(self: *ArenaPlanner, byte_len: usize) u64 {
        const off = alignUp(self.offset, 64);
        self.offset = off + byte_len;
        return @intCast(off);
    }
};

/// Per-visit offsets into the consolidated head-major power-of-2 KV cache and `.private` ShortConv arenas.
const VisitSlot = struct {
    k_cache_off: u64,
    v_cache_off: u64,
    k_sconv_off: u64,
    v_sconv_off: u64,
    attn_sconv_off: u64,
    mlp_sconv_off: u64,
    k_sconv_snap_off: u64,
    v_sconv_snap_off: u64,
    attn_sconv_snap_off: u64,
    mlp_sconv_snap_off: u64,
    cap: usize, // power of 2
    mask: u32, // cap - 1
};

const PrefixCheckpoint = struct {
    pos: usize = 0,
    slot: usize = 0,
    owner_slot: u8 = 0,
    valid: bool = false,
    has_final_h: bool = false,
    has_dspark_newest: bool = false,
};

const SlotPrefixMeta = struct {
    tokens: std.ArrayList(u32) = .empty,
    cached_len: usize = 0,
    cached_dspark_len: usize = 0,
    had_images: bool = false,
    image_hash: u64 = 0,
    max_written_pos: usize = 0,
};

const InPassCkptPlan = struct {
    num_ckpts: usize = 0,
    tok_counts: [MAX_PREFIX_CHECKPOINTS]u32 = @splat(0),
    slots: [MAX_PREFIX_CHECKPOINTS]u32 = @splat(0),
};

/// Offsets into the unified `.private` GPU scratch arena (`scratch_buf`).
/// Attention-phase and MLP-phase scratch regions alias memory after `phase_base`.
const ScratchLayout = struct {
    total_bytes: usize,
    bf16_arena: bool = false,
    hint8_f32: bool,

    // Persistent across visits
    x_a: u64, // [M, H] F32 (ping-pong A)
    x_b: u64, // [M, H] F32 (ping-pong B)
    residual: u64, // [M, H] F32
    prelude_x: u64, // [M, H] F32
    blocks: u64, // [MAX_ATTN_RES_BLOCKS, M, H] F32
    bank: u64, // [MAX_BANK_SLOTS, M, H] F32
    msg: u64, // [4, M, H] F32
    final_h: u64, // [M, H] F32

    // Attention-phase sub-arena
    res_qkv: u64, // [3, M, H] F32
    gate_pair_0: u64, // [M, 2*H] F32
    gate_pair_1: u64, // [M, 2*H] F32
    gate_pair_2: u64, // [M, 2*H] F32
    gate_mid_0: u64, // [M, gate_rank] F32
    gate_mid_1: u64, // [M, gate_rank] F32
    gate_mid_2: u64, // [M, gate_rank] F32
    q_in: u64, // [M, H] F32
    k_in: u64, // [M, H] F32
    v_in: u64, // [M, H] F32
    q_norm: u64, // [M, H] F32
    k_norm: u64, // [M, H] F32
    v_norm: u64, // [M, H] F32
    q: u64, // [M, Q] F32
    k: u64, // [M, KV] F32
    v: u64, // [M, KV] F32
    k_dyn_w: u64, // [M, kv_heads * 4] F32
    v_dyn_w: u64, // [M, kv_heads * 4] F32
    r: u64, // [M, R] F32
    gate: u64, // [M, Q] F32
    sink: u64, // [M, H_heads] F32
    attn_out: u64, // [M, Q] F32
    o_proj: u64, // [M, H] F32
    sdpa_partial_ml: u64, // [MAX_VERIFY_TOKENS, H_heads, MAX_SPLIT_K, 2] F32
    sdpa_partial_acc: u64, // [MAX_VERIFY_TOKENS, H_heads, MAX_SPLIT_K, HD] F32
    // HINT8 pre-rotated / Dual-FP16 / W8A8 activation scratch
    hint8_act_0: u64,
    hint8_act_1: u64,
    hint8_act_2: u64,
    hint8_act_scales: u64,
    hint8_scale_stride: u64,

    // MLP-phase sub-arena (aliases Attention-phase sub-arena)
    mlp_in: u64, // [M, H] F32
    mlp_norm: u64, // [M, H] F32
    mlp_gate_pair: u64, // [M, 2*H] F32
    mlp_gate_mid: u64, // [M, gate_rank] F32
    router_logits: u64, // [M, E] F32
    expert_ids: u64, // [M, top_k] u32
    expert_weights: u64, // [M, top_k] F32
    moe_mid: u64, // [M, top_k, I] F32
    moe_out: u64, // [M, H] F32
    // Indirect grouped MoE scratch (m >= 2)
    moe_sorted_mt: u64, // [M * top_k] u32
    moe_chunk_meta: u64, // [M * top_k] MoeChunkMeta (16B each; lo bucket in split mode)
    moe_chunk_meta_hi: u64, // [max(M * top_k / 4 + 1, 16)] MoeChunkMeta (hi bucket in split mode)
    moe_indirect_w13: u64, // [8] u32 (32B: +0 lo, +16 hi)
    moe_indirect_w2: u64, // [8] u32 (32B: +0 lo, +16 hi)
    moe_down_out: u64, // [M * top_k, H] F32

    // Unembed argmax stage-1 partial buffers (aliases phase_base — used only at end after loop!)
    unembed_partial_vals: u64, // [num_tgs] F32
    unembed_partial_ids: u64, // [num_tgs] u32
    unembed_partial_flags: u64, // [num_tgs] u32
    unembed_x_bf16: u64, // [16, H] BF16 for native BF16-input NAX unembed (2 <= m <= 16)
    hint8_unembed_act: u64,
    hint8_unembed_scales: u64,

    fn resized(self: ScratchLayout, cfg: Inkling2Config, max_chunk: usize) ScratchLayout {
        return plan(cfg, max_chunk, self.bf16_arena, self.hint8_f32);
    }

    fn plan(cfg: Inkling2Config, max_chunk: usize, bf16_arena: bool, hint8_f32: bool) ScratchLayout {
        const M = max_chunk;
        const H = cfg.hidden_size;
        const Q = cfg.qDim();
        const KV = cfg.kvDim();
        const R = cfg.relDim();
        const E = cfg.n_routed_experts;
        const K = cfg.num_experts_per_tok;
        const I = cfg.moe_intermediate_size;
        const GR = @max(cfg.gate_rank, 1);
        const eb: usize = if (bf16_arena) 2 else 4;

        var p = ArenaPlanner{};
        const x_a = p.alloc(M * H * eb);
        const x_b = p.alloc(M * H * eb);
        const residual = p.alloc(M * H * eb);
        const prelude_x = p.alloc(M * H * eb);
        const blocks = p.alloc(MAX_ATTN_RES_BLOCKS * M * H * eb);
        const bank = p.alloc(MAX_BANK_SLOTS * M * H * eb);
        const msg = p.alloc(4 * M * H * eb);
        const final_h = p.alloc(M * H * 4);

        const phase_base = p.offset;

        // Attention phase
        var ap = ArenaPlanner{ .offset = phase_base };
        const res_qkv = ap.alloc(3 * M * H * eb);
        const gate_pair_bytes: usize = if (bf16_arena) 64 else M * 2 * H * 4;
        const gate_pair_0 = ap.alloc(gate_pair_bytes);
        const gate_pair_1 = ap.alloc(gate_pair_bytes);
        const gate_pair_2 = ap.alloc(gate_pair_bytes);
        const gate_mid_0 = ap.alloc(M * GR * 4);
        const gate_mid_1 = ap.alloc(M * GR * 4);
        const gate_mid_2 = ap.alloc(M * GR * 4);
        const q_in = ap.alloc(M * H * eb);
        const k_in = ap.alloc(M * H * eb);
        const v_in = ap.alloc(M * H * eb);
        const q_norm = ap.alloc(M * H * eb);
        const k_norm = ap.alloc(M * H * eb);
        const v_norm = ap.alloc(M * H * eb);
        const q = ap.alloc(M * Q * eb);
        const k = ap.alloc(M * KV * eb);
        const v = ap.alloc(M * KV * eb);
        const k_dyn_w = ap.alloc(M * cfg.num_key_value_heads * 4 * eb);
        const v_dyn_w = ap.alloc(M * cfg.num_key_value_heads * 4 * eb);
        const r = ap.alloc(M * R * eb);
        const gate = ap.alloc(M * Q * eb);
        const sink = ap.alloc(M * cfg.num_attention_heads * eb);
        const attn_out = ap.alloc(M * Q * eb);
        const o_proj = ap.alloc(M * H * eb);
        const sdpa_partial_ml = ap.alloc(MAX_VERIFY_TOKENS * cfg.num_attention_heads * MAX_SPLIT_K * 2 * 4);
        const sdpa_partial_acc = ap.alloc(MAX_VERIFY_TOKENS * cfg.num_attention_heads * MAX_SPLIT_K * cfg.head_dim * 4);
        const h8_k_max = @max(H, Q);
        const h8_blocks_max = @max(h8_k_max / hint8_mod.HINT8_BLOCK_SIZE, 1);
        const hint8_scale_stride: u64 = @intCast(alignUp(h8_blocks_max * M * 4, 256));
        // Non-NAX GEMV rotates all M rows to FP32, including concurrent Q/K/V.
        const act_bytes_per_col = hint8_mod.activationBytesPerColumn(M, !hint8_f32);
        const hint8_act_0 = ap.alloc(alignUp(act_bytes_per_col * h8_k_max, 256));
        const hint8_act_1 = ap.alloc(alignUp(act_bytes_per_col * H, 256));
        const hint8_act_2 = ap.alloc(alignUp(act_bytes_per_col * H, 256));
        const hint8_act_scales = ap.alloc(@intCast(3 * hint8_scale_stride));

        // MLP phase (aliases Attention phase)
        var mp = ArenaPlanner{ .offset = phase_base };
        const mlp_in = mp.alloc(M * H * eb);
        const mlp_norm = mp.alloc(M * H * eb);
        const mlp_gate_pair = mp.alloc(gate_pair_bytes);
        const mlp_gate_mid = mp.alloc(M * GR * 4);
        const router_logits = mp.alloc(M * E * 4);
        const expert_ids = mp.alloc(M * K * 4);
        const expert_weights = mp.alloc(M * K * 4);
        const moe_mid = mp.alloc(M * K * I * 4);
        const moe_out = mp.alloc(M * H * eb);
        const moe_sorted_mt = mp.alloc(M * K * 4);
        const moe_chunk_meta = mp.alloc(M * K * @sizeOf(kernels_mod.MoeChunkMeta));
        const moe_chunk_meta_hi = mp.alloc(@max((M * K) / 4 + 1, 16) * @sizeOf(kernels_mod.MoeChunkMeta));
        const moe_indirect_w13 = mp.alloc(32);
        const moe_indirect_w2 = mp.alloc(32);
        const moe_down_out = mp.alloc(M * K * H * eb);

        // Unembed argmax stage-1 partial buffers (aliases phase_base — only runs after 48 visits complete)
        var up = ArenaPlanner{ .offset = phase_base };
        const unembed_tgs = (cfg.unpadded_vocab_size + 63) / 64;
        const unembed_partial_vals = up.alloc(MAX_VERIFY_TOKENS * unembed_tgs * 4);
        const unembed_partial_ids = up.alloc(MAX_VERIFY_TOKENS * unembed_tgs * 4);
        const unembed_partial_flags = up.alloc(MAX_VERIFY_TOKENS * unembed_tgs * 4);
        const unembed_x_bf16 = up.alloc(16 * H * 2);
        const hint8_unembed_act = up.alloc(alignUp(@max(MAX_VERIFY_TOKENS * H * 4, 16 * H * 2), 256));
        const hint8_unembed_scales = up.alloc(alignUp(@max(H / hint8_mod.HINT8_BLOCK_SIZE, 1) * MAX_VERIFY_TOKENS * 4, 256));

        return .{
            .total_bytes = @max(@max(ap.offset, mp.offset), up.offset),
            .bf16_arena = bf16_arena,
            .hint8_f32 = hint8_f32,
            .x_a = x_a,
            .x_b = x_b,
            .residual = residual,
            .prelude_x = prelude_x,
            .blocks = blocks,
            .bank = bank,
            .msg = msg,
            .final_h = final_h,
            .res_qkv = res_qkv,
            .gate_pair_0 = gate_pair_0,
            .gate_pair_1 = gate_pair_1,
            .gate_pair_2 = gate_pair_2,
            .gate_mid_0 = gate_mid_0,
            .gate_mid_1 = gate_mid_1,
            .gate_mid_2 = gate_mid_2,
            .q_in = q_in,
            .k_in = k_in,
            .v_in = v_in,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .v_norm = v_norm,
            .q = q,
            .k = k,
            .v = v,
            .k_dyn_w = k_dyn_w,
            .v_dyn_w = v_dyn_w,
            .r = r,
            .gate = gate,
            .sink = sink,
            .attn_out = attn_out,
            .o_proj = o_proj,
            .sdpa_partial_ml = sdpa_partial_ml,
            .sdpa_partial_acc = sdpa_partial_acc,
            .hint8_act_0 = hint8_act_0,
            .hint8_act_1 = hint8_act_1,
            .hint8_act_2 = hint8_act_2,
            .hint8_act_scales = hint8_act_scales,
            .hint8_scale_stride = hint8_scale_stride,
            .mlp_in = mlp_in,
            .mlp_norm = mlp_norm,
            .mlp_gate_pair = mlp_gate_pair,
            .mlp_gate_mid = mlp_gate_mid,
            .router_logits = router_logits,
            .expert_ids = expert_ids,
            .expert_weights = expert_weights,
            .moe_mid = moe_mid,
            .moe_out = moe_out,
            .moe_sorted_mt = moe_sorted_mt,
            .moe_chunk_meta = moe_chunk_meta,
            .moe_chunk_meta_hi = moe_chunk_meta_hi,
            .moe_indirect_w13 = moe_indirect_w13,
            .moe_indirect_w2 = moe_indirect_w2,
            .moe_down_out = moe_down_out,
            .unembed_partial_vals = unembed_partial_vals,
            .unembed_partial_ids = unembed_partial_ids,
            .unembed_partial_flags = unembed_partial_flags,
            .unembed_x_bf16 = unembed_x_bf16,
            .hint8_unembed_act = hint8_unembed_act,
            .hint8_unembed_scales = hint8_unembed_scales,
        };
    }
};

pub const Inkling2Session = struct {
    pub const MAX_BATCH_SLOTS = session_module.MAX_BATCH_SLOTS;
    pub const BatchSlotId = session_module.BatchSlotId;
    pub const BatchPrefillResult = session_module.BatchPrefillResult;
    pub const BatchStepResult = session_module.BatchStepResult;
    pub const EncodedImage = vision_mod.EncodedImage;

    allocator: std.mem.Allocator,
    device: *Device,
    kernels: *const Inkling2KernelLib,
    weights: *const Inkling2MetalWeights,
    cfg: Inkling2Config,
    max_seq: usize,
    pos: usize = 0,
    max_global_cap: usize = 0,
    max_sliding_cap: usize = 0,
    kv_global_cap: usize = 0,
    kv_sliding_cap: usize = 0,
    sliding_cap: usize = 0,
    sliding_slack: usize = 0,

    // Consolidated `.private` GPU arenas
    visits: []VisitSlot,
    kv_slot_bytes: u64,
    sconv_slot_bytes: u64,
    sconv_snap_slot_bytes: u64,
    batch_slots_cap: usize = 1,
    sconv_snap_slots_cap: usize = 0,
    max_chunk_cap: usize = MAX_BATCH_CHUNK,
    scratch_chunk_cap: usize = INITIAL_BATCH_CHUNK,
    preloaded_emb_cap: usize = INITIAL_BATCH_CHUNK,
    kv_cache_buf: Buffer, // .private long-lived: [batch_slots_cap] head-major power-of-2 K & V caches
    sconv_buf: Buffer, // .private long-lived: [batch_slots_cap] all 48 visits' live ShortConv states
    sconv_snap_buf: Buffer, // .private lazily allocated on first speculative verify
    scratch_buf: Buffer, // .private transient: all GPU-only activation/MoE scratch
    scratch: ScratchLayout,

    // GPU ShortConv state control (0-dispatch rollback & lazy GPU zeroing)
    sconv_needs_zero: bool = true,
    pending_conv_rollback: i32 = -1,
    sconv_snap_parity: [MAX_SPEC_BATCH_SLOTS]u1 = @splat(0),
    last_snap_base: [MAX_SPEC_BATCH_SLOTS]i32 = @splat(0),

    // Deferred DSpark tap-ingest handoff (fused into next draftBlockFixedWithIngest/draftBatchSlots or forward CB)
    pending_dspark_row_off: usize = 0,
    pending_dspark_m: usize = 0,
    pending_dspark_start_pos: usize = 0,

    // CPU-shared I/O buffers
    tok_ids_buf: Buffer, // [max_seq] u32
    pos_buf: Buffer, // [MAX_PREFILL_POS_SLOTS] u32
    rollback_buf: Buffer, // [MAX_SPEC_BATCH_SLOTS * 2] i32: { restore_snap_idx, save_snap_base }
    slot_ids_buf: Buffer, // [max(MAX_BATCH_SLOTS, MAX_VERIFY_TOKENS)] u32
    slot_meta_buf: Buffer, // [MAX_SPEC_BATCH_SLOTS] BatchSpecSlotMeta
    preloaded_emb_buf: Buffer, // [scratch_chunk_cap, H] F32
    logits_buf: Buffer, // [MAX_VERIFY_TOKENS, unpadded_vocab] F32
    argmax_ids_buf: Buffer, // [MAX_VERIFY_TOKENS] u32
    argmax_vals_buf: Buffer, // [MAX_VERIFY_TOKENS] F32
    argmax_flags_buf: Buffer, // [MAX_VERIFY_TOKENS] u32
    topk_ids_buf: Buffer, // [MAX_VERIFY_TOKENS, MAX_TOPK] u32
    topk_vals_buf: Buffer, // [MAX_VERIFY_TOKENS, MAX_TOPK] F32
    topk_flags_buf: Buffer, // [MAX_VERIFY_TOKENS] u32
    topk_sum_exp_buf: Buffer, // [MAX_VERIFY_TOKENS] F32
    taps_buf: ?Buffer = null, // .private: [tap_count, scratch_chunk_cap, H] F32

    // Reusable Metal 4 m=1 decode, B=2..8 batched decode, and m=2..16 speculative verify CB tapes
    cached_decode_cb: ?metal.CommandBuffer = null,
    cached_decode_key: ?DecodeCbKey = null,
    cached_batch_cb: ?metal.CommandBuffer = null,
    cached_batch_key: ?BatchCbKey = null,
    cached_verify_cbs: [MAX_VERIFY_CB_CACHE]CachedVerifyCb = @splat(.{}),
    cached_batch_spec_cbs: [MAX_BATCH_SPEC_CB_CACHE]CachedBatchSpecCb = @splat(.{}),
    verify_cb_tick: u64 = 0,
    last_forward_recorded_cold_cb: bool = false,

    // Persistent sampling & verification scratch (zero per-step heap churn in stepBatch / stepSlotSpeculative)
    samp_scratch: generation.sampler.SamplerScratch = .{},
    sparse_verify_scratch: generation.speculative.SparseVerifyScratch = .{},

    // Hybrid KV + ShortConv prefix cache (reuses intact KV slots + GPU-blitted ShortConv/final_h/DSpark checkpoints)
    prefix_sconv_pool: ?Buffer = null, // .private lazily allocated on first checkpoint save
    prefix_final_h_pool: ?Buffer = null, // .private [prefix_pool_slots_cap, H] F32 for 0-rem exact-match hits
    prefix_dspark_newest_pool: ?Buffer = null, // .private [prefix_pool_slots_cap, H] F32 for 0-rem DSpark state
    prefix_cache_budget_bytes: ?u64 = null,
    prefix_ckpt_max_slots: usize = MAX_PREFIX_CHECKPOINTS,
    prefix_pool_slots_cap: usize = 0,
    prefix_ckpts: [MAX_PREFIX_CHECKPOINTS]PrefixCheckpoint = @splat(.{}),
    prefix_ckpt_next_slot: usize = 0,
    cached_tokens: []u32,
    cached_len: usize = 0,
    cached_dspark_len: usize = 0,
    cached_had_images: bool = false,
    cached_image_hash: u64 = 0,
    max_written_pos: usize = 0,
    slot_prefix_meta: [session_module.MAX_BATCH_SLOTS]SlotPrefixMeta = @splat(.{}),
    slot_last_used_tick: [session_module.MAX_BATCH_SLOTS]u64 = @splat(0),
    slot_cache_tick: u64 = 0,

    // Continuous-batching multi-slot states (`B_max = 8`) & persistent GPU VisionEncoder
    batch_slots: [session_module.MAX_BATCH_SLOTS]BatchSlotState = @splat(.{}),
    vision_enc: ?vision_mod.VisionEncoder = null,

    dspark: ?DSparkSession = null,
    dflash2: ?DFlash2Session = null,
    taps_count: usize = 0,
    suffix: generation.AdaptiveSuffixDrafter,
    slot_suffix: [MAX_SPEC_BATCH_SLOTS - 1]generation.AdaptiveSuffixDrafter,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        kernels: *const Inkling2KernelLib,
        weights: *const Inkling2MetalWeights,
        max_seq: usize,
    ) !Inkling2Session {
        const cfg = weights.config;
        try cfg.validate();
        const H = cfg.hidden_size;
        const KV = cfg.kvDim();
        const M = INITIAL_BATCH_CHUNK;
        const n_visits = cfg.totalVisits();

        const visits = try allocator.alloc(VisitSlot, n_visits);
        errdefer allocator.free(visits);

        // Tight sliding-window KV cap (`8 * sliding_window_size = 8192` on >=48 GiB Macs so 8K chunks
        // run at full `MAX_BATCH_CHUNK` with 7168-tok prefix-fork slack; `4096` on >=24 GiB; `2048` on
        // smaller Macs) and dynamic KV growth starting at `min(max_seq, 1024)` so short sessions stay lean.
        const max_global_cap = nextPow2(max_seq);
        const sliding_mult: usize = if (device.info.recommended_max_working_set_size >= 48 * 1024 * 1024 * 1024)
            8
        else if (device.info.recommended_max_working_set_size >= 24 * 1024 * 1024 * 1024)
            4
        else
            2;
        const max_sliding_cap = nextPow2(@min(max_global_cap, cfg.sliding_window_size * sliding_mult));
        const hw_chunk_cap: usize = if (device.info.recommended_max_working_set_size >= 48 * 1024 * 1024 * 1024)
            MAX_BATCH_CHUNK
        else if (device.info.recommended_max_working_set_size >= 24 * 1024 * 1024 * 1024)
            LARGE_BATCH_CHUNK
        else
            2048;
        // Never allocate prefill scratch larger than the maximum non-wrapping chunk size.
        const max_chunk_cap: usize = if (max_sliding_cap < max_global_cap)
            @min(hw_chunk_cap, max_sliding_cap)
        else
            @min(hw_chunk_cap, max_global_cap);

        const init_kv_cap = nextPow2(@min(max_seq, 1024));
        const kv_global_cap = init_kv_cap;
        const kv_sliding_cap = @min(init_kv_cap, max_sliding_cap);
        const sliding_cap = kv_sliding_cap;
        const sliding_slack = kv_sliding_cap -| cfg.sliding_window_size;

        var kv_plan = ArenaPlanner{};
        var sc_plan = ArenaPlanner{};
        var snap_plan = ArenaPlanner{};

        for (0..n_visits) |vi| {
            const vinfo = cfg.visitInfo(vi);
            const is_global = cfg.is_global[vinfo.layer_idx];
            const cap = if (is_global) kv_global_cap else kv_sliding_cap;
            visits[vi] = .{
                .k_cache_off = kv_plan.alloc(cap * KV * 2),
                .v_cache_off = kv_plan.alloc(cap * KV * 2),
                .k_sconv_off = sc_plan.alloc(3 * KV * 4),
                .v_sconv_off = sc_plan.alloc(3 * KV * 4),
                .attn_sconv_off = sc_plan.alloc(3 * H * 4),
                .mlp_sconv_off = sc_plan.alloc(3 * H * 4),
                .k_sconv_snap_off = snap_plan.alloc(MAX_VERIFY_TOKENS * 3 * KV * 4),
                .v_sconv_snap_off = snap_plan.alloc(MAX_VERIFY_TOKENS * 3 * KV * 4),
                .attn_sconv_snap_off = snap_plan.alloc(MAX_VERIFY_TOKENS * 3 * H * 4),
                .mlp_sconv_snap_off = snap_plan.alloc(MAX_VERIFY_TOKENS * 3 * H * 4),
                .cap = cap,
                .mask = @intCast(cap - 1),
            };
        }

        const kv_slot_bytes: u64 = alignUp(@intCast(@max(kv_plan.offset, 256)), 256);
        const sconv_slot_bytes: u64 = alignUp(@intCast(@max(sc_plan.offset, 256)), 256);
        const sconv_snap_slot_bytes: u64 = alignUp(@intCast(@max(snap_plan.offset, 256)), 256);

        var kv_cache_buf = try Buffer.initWithTier(device, @intCast(kv_slot_bytes), .private, .long_lived);
        errdefer kv_cache_buf.deinit();
        var sconv_buf = try Buffer.initWithTier(device, @intCast(sconv_slot_bytes), .private, .long_lived);
        errdefer sconv_buf.deinit();
        // Lazily allocate the 122 MB/slot verify snapshot arena on first speculative verify.
        var sconv_snap_buf = try Buffer.initWithTier(device, 64, .private, .transient);
        errdefer sconv_snap_buf.deinit();

        const bf16_arena = canUseBf16ArenaFor(cfg, kernels, weights);
        const hint8_f32 = weights.hint8 != null and !(kernels.hint8 orelse return error.InvalidConfig).supports_nax;
        const scratch = ScratchLayout.plan(cfg, M, bf16_arena, hint8_f32);
        var scratch_buf = try Buffer.initWithTier(device, @max(scratch.total_bytes, 64), .private, .transient);
        errdefer scratch_buf.deinit();

        const token_capacity = @max(max_seq, max_chunk_cap, MAX_SPEC_BATCH_TOTAL_TOKENS, session_module.MAX_BATCH_SLOTS);
        var tok_ids_buf = try Buffer.initWithTier(device, token_capacity * 4, .shared, .transient);
        errdefer tok_ids_buf.deinit();
        var pos_buf = try Buffer.initWithTier(device, MAX_PREFILL_POS_SLOTS * 4, .shared, .transient);
        errdefer pos_buf.deinit();
        var rollback_buf = try Buffer.initWithTier(device, MAX_SPEC_BATCH_SLOTS * 2 * 4, .shared, .transient);
        errdefer rollback_buf.deinit();
        var slot_ids_buf = try Buffer.initWithTier(device, @as(usize, @max(session_module.MAX_BATCH_SLOTS, MAX_VERIFY_TOKENS)) * 4, .shared, .transient);
        errdefer slot_ids_buf.deinit();
        var slot_meta_buf = try Buffer.initWithTier(device, MAX_SPEC_BATCH_SLOTS * @sizeOf(kernels_mod.BatchSpecSlotMeta), .shared, .transient);
        errdefer slot_meta_buf.deinit();
        var preloaded_emb_buf = try Buffer.initWithTier(device, M * H * 4, .shared, .transient);
        errdefer preloaded_emb_buf.deinit();
        var logits_buf = try Buffer.initWithTier(device, MAX_VERIFY_TOKENS * cfg.unpadded_vocab_size * 4, .shared, .transient);
        errdefer logits_buf.deinit();
        var argmax_ids_buf = try Buffer.initWithTier(device, MAX_VERIFY_TOKENS * 4, .shared, .transient);
        errdefer argmax_ids_buf.deinit();
        var argmax_vals_buf = try Buffer.initWithTier(device, MAX_VERIFY_TOKENS * 4, .shared, .transient);
        errdefer argmax_vals_buf.deinit();
        var argmax_flags_buf = try Buffer.initWithTier(device, MAX_VERIFY_TOKENS * 4, .shared, .transient);
        errdefer argmax_flags_buf.deinit();
        var topk_ids_buf = try Buffer.initWithTier(device, MAX_VERIFY_TOKENS * MAX_TOPK * 4, .shared, .transient);
        errdefer topk_ids_buf.deinit();
        var topk_vals_buf = try Buffer.initWithTier(device, MAX_VERIFY_TOKENS * MAX_TOPK * 4, .shared, .transient);
        errdefer topk_vals_buf.deinit();
        var topk_flags_buf = try Buffer.initWithTier(device, MAX_VERIFY_TOKENS * 4, .shared, .transient);
        errdefer topk_flags_buf.deinit();
        var topk_sum_exp_buf = try Buffer.initWithTier(device, MAX_VERIFY_TOKENS * 4, .shared, .transient);
        errdefer topk_sum_exp_buf.deinit();

        const cached_tokens = try allocator.alloc(u32, max_seq);
        errdefer allocator.free(cached_tokens);

        var dspark: ?DSparkSession = null;
        var dflash2: ?DFlash2Session = null;
        var taps_buf: ?Buffer = null;
        var taps_count: usize = 0;
        if (weights.dspark != null) {
            dspark = try DSparkSession.init(allocator, device, kernels, weights, max_seq, max_chunk_cap);
            taps_count = @max(taps_count, cfg.dspark.tap_count);
        }
        errdefer if (dspark) |*d| d.deinit();
        if (weights.dflash2 != null) {
            dflash2 = try DFlash2Session.init(allocator, device, kernels, weights, max_seq, max_chunk_cap);
            taps_count = @max(taps_count, weights.dflash2.?.config.tap_count);
        }
        errdefer if (dflash2) |*df| df.deinit();
        if (taps_count > 0) {
            taps_buf = try Buffer.initWithTier(device, taps_count * M * H * 4, .private, .transient);
        }
        errdefer if (taps_buf) |*tb| tb.deinit();

        // Prefix checkpoint pools (`prefix_sconv_pool` ~122 MB) stay lazily allocated on first save!
        const prefix_sconv_pool: ?Buffer = null;
        const prefix_final_h_pool: ?Buffer = null;
        const prefix_dspark_newest_pool: ?Buffer = null;

        var suffix_cfg: generation.SuffixConfig = .{};
        if (comptime @hasField(generation.SuffixConfig, "boundary_token_min")) {
            suffix_cfg.boundary_token_min = 199_999;
        }
        var suffix = try generation.AdaptiveSuffixDrafter.init(allocator, suffix_cfg);
        errdefer suffix.deinit();

        var slot_suffix_cfg: generation.SuffixConfig = .{
            .enable_cross_turn = false,
            .max_total_tokens = 16_384,
        };
        if (comptime @hasField(generation.SuffixConfig, "boundary_token_min")) {
            slot_suffix_cfg.boundary_token_min = 199_999;
        }
        var slot_suffix: [MAX_SPEC_BATCH_SLOTS - 1]generation.AdaptiveSuffixDrafter = undefined;
        var slot_suf_built: usize = 0;
        errdefer {
            for (0..slot_suf_built) |i| slot_suffix[i].deinit();
        }
        for (0..MAX_SPEC_BATCH_SLOTS - 1) |i| {
            slot_suffix[i] = try generation.AdaptiveSuffixDrafter.init(allocator, slot_suffix_cfg);
            slot_suf_built += 1;
        }

        metal.c_abi.refract_metal_device_flush_residency(device.handle);

        return .{
            .allocator = allocator,
            .device = device,
            .kernels = kernels,
            .weights = weights,
            .cfg = cfg,
            .max_seq = max_seq,
            .max_global_cap = max_global_cap,
            .max_sliding_cap = max_sliding_cap,
            .kv_global_cap = kv_global_cap,
            .kv_sliding_cap = kv_sliding_cap,
            .sliding_cap = sliding_cap,
            .sliding_slack = sliding_slack,
            .visits = visits,
            .kv_slot_bytes = kv_slot_bytes,
            .sconv_slot_bytes = sconv_slot_bytes,
            .sconv_snap_slot_bytes = sconv_snap_slot_bytes,
            .batch_slots_cap = 1,
            .sconv_snap_slots_cap = 0,
            .max_chunk_cap = max_chunk_cap,
            .scratch_chunk_cap = M,
            .preloaded_emb_cap = M,
            .kv_cache_buf = kv_cache_buf,
            .sconv_buf = sconv_buf,
            .sconv_snap_buf = sconv_snap_buf,
            .scratch_buf = scratch_buf,
            .scratch = scratch,
            .tok_ids_buf = tok_ids_buf,
            .pos_buf = pos_buf,
            .rollback_buf = rollback_buf,
            .slot_ids_buf = slot_ids_buf,
            .slot_meta_buf = slot_meta_buf,
            .preloaded_emb_buf = preloaded_emb_buf,
            .logits_buf = logits_buf,
            .argmax_ids_buf = argmax_ids_buf,
            .argmax_vals_buf = argmax_vals_buf,
            .argmax_flags_buf = argmax_flags_buf,
            .topk_ids_buf = topk_ids_buf,
            .topk_vals_buf = topk_vals_buf,
            .topk_flags_buf = topk_flags_buf,
            .topk_sum_exp_buf = topk_sum_exp_buf,
            .taps_buf = taps_buf,
            .prefix_sconv_pool = prefix_sconv_pool,
            .prefix_final_h_pool = prefix_final_h_pool,
            .prefix_dspark_newest_pool = prefix_dspark_newest_pool,
            .cached_tokens = cached_tokens,
            .dspark = dspark,
            .dflash2 = dflash2,
            .taps_count = taps_count,
            .suffix = suffix,
            .slot_suffix = slot_suffix,
        };
    }

    pub fn deinit(self: *Inkling2Session) void {
        if (self.cached_decode_cb) |*cb| {
            cb.deinit();
            self.cached_decode_cb = null;
            self.cached_decode_key = null;
        }
        if (self.cached_batch_cb) |*cb| {
            cb.deinit();
            self.cached_batch_cb = null;
            self.cached_batch_key = null;
        }
        for (&self.cached_verify_cbs) |*e| {
            if (e.cb) |*cb| cb.deinit();
            e.* = .{};
        }
        for (&self.cached_batch_spec_cbs) |*e| {
            if (e.cb) |*cb| cb.deinit();
            e.* = .{};
        }
        self.samp_scratch.deinit(self.allocator);
        self.sparse_verify_scratch.deinit(self.allocator);
        if (self.vision_enc) |*ve| {
            ve.deinit();
            self.vision_enc = null;
        }
        for (&self.batch_slots) |*bs| {
            bs.penalties.deinit(self.allocator);
            bs.in_use = false;
        }
        if (self.dflash2) |*df| df.deinit();
        if (self.dspark) |*d| d.deinit();
        if (self.taps_buf) |*tb| tb.deinit();
        if (self.prefix_sconv_pool) |*p| p.deinit();
        if (self.prefix_final_h_pool) |*p| p.deinit();
        if (self.prefix_dspark_newest_pool) |*p| p.deinit();
        self.suffix.deinit();
        for (&self.slot_suffix) |*ss| ss.deinit();
        for (1..session_module.MAX_BATCH_SLOTS) |s| {
            self.slot_prefix_meta[s].tokens.deinit(self.allocator);
        }
        self.allocator.free(self.cached_tokens);
        self.allocator.free(self.visits);
        self.kv_cache_buf.deinit();
        self.sconv_buf.deinit();
        self.sconv_snap_buf.deinit();
        self.scratch_buf.deinit();
        self.tok_ids_buf.deinit();
        self.pos_buf.deinit();
        self.rollback_buf.deinit();
        self.slot_ids_buf.deinit();
        self.slot_meta_buf.deinit();
        self.preloaded_emb_buf.deinit();
        self.logits_buf.deinit();
        self.argmax_ids_buf.deinit();
        self.argmax_vals_buf.deinit();
        self.argmax_flags_buf.deinit();
        self.topk_ids_buf.deinit();
        self.topk_vals_buf.deinit();
        self.topk_flags_buf.deinit();
        self.topk_sum_exp_buf.deinit();
    }

    fn invalidateDecodeCb(self: *Inkling2Session) void {
        if (self.cached_decode_cb) |*cb| cb.deinit();
        self.cached_decode_cb = null;
        self.cached_decode_key = null;
        if (self.cached_batch_cb) |*cb| cb.deinit();
        self.cached_batch_cb = null;
        self.cached_batch_key = null;
        for (&self.cached_verify_cbs) |*e| {
            if (e.cb) |*cb| cb.deinit();
            e.* = .{};
        }
        for (&self.cached_batch_spec_cbs) |*e| {
            if (e.cb) |*cb| cb.deinit();
            e.* = .{};
        }
    }

    /// Dynamically grows global (`1024 -> 2048 -> 4096 -> ... -> max_global_cap`) and sliding
    /// (`1024 -> 2048`, capped at `2 * sliding_window_size`) KV caches on demand, preserving all
    /// live slots' head-major KV data (and skipping GPU copy entirely when all slots are empty).
    fn ensureKvCap(self: *Inkling2Session, needed_tokens: usize) !void {
        const want = nextPow2(@max(needed_tokens, 1));
        const need_global = @min(self.max_global_cap, want);
        const need_sliding = @min(self.max_sliding_cap, want);
        if (need_global <= self.kv_global_cap and need_sliding <= self.kv_sliding_cap) return;

        const new_global_cap = @max(self.kv_global_cap, need_global);
        const new_sliding_cap = @max(self.kv_sliding_cap, need_sliding);
        const n_visits = self.visits.len;
        const KV = self.cfg.kvDim();
        const num_kv_heads = self.cfg.num_key_value_heads;
        const head_dim = self.cfg.head_dim;

        const new_visits = try self.allocator.alloc(VisitSlot, n_visits);
        defer self.allocator.free(new_visits);

        var kv_plan = ArenaPlanner{};
        for (0..n_visits) |vi| {
            const vinfo = self.cfg.visitInfo(vi);
            const is_global = self.cfg.is_global[vinfo.layer_idx];
            const cap = if (is_global) new_global_cap else new_sliding_cap;
            new_visits[vi] = self.visits[vi];
            new_visits[vi].k_cache_off = kv_plan.alloc(cap * KV * 2);
            new_visits[vi].v_cache_off = kv_plan.alloc(cap * KV * 2);
            new_visits[vi].cap = cap;
            new_visits[vi].mask = @intCast(cap - 1);
        }

        const new_kv_slot_bytes: u64 = alignUp(@intCast(@max(kv_plan.offset, 256)), 256);
        const new_kv_total_bytes: usize = @intCast(new_kv_slot_bytes * self.batch_slots_cap);
        var new_kv = try Buffer.initWithTier(self.device, new_kv_total_bytes, .private, .long_lived);
        errdefer new_kv.deinit();
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);

        var any_live = (self.pos > 0 or self.cached_len > 0 or self.max_written_pos > 0);
        for (0..self.batch_slots_cap) |s| {
            if ((self.batch_slots[s].in_use and self.batch_slots[s].pos > 0) or
                self.slotCachedLen(s) > 0 or self.slotMaxWrittenPos(s) > 0)
            {
                any_live = true;
            }
        }

        if (any_live) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            for (0..self.batch_slots_cap) |s| {
                const slot_live = if (s == 0)
                    (self.pos > 0 or self.cached_len > 0 or self.max_written_pos > 0)
                else
                    ((self.batch_slots[s].in_use and self.batch_slots[s].pos > 0) or
                        self.slotCachedLen(s) > 0 or self.slotMaxWrittenPos(s) > 0);
                if (!slot_live) continue;
                const old_base: u64 = @as(u64, s) * self.kv_slot_bytes;
                const new_base: u64 = @as(u64, s) * new_kv_slot_bytes;
                for (0..n_visits) |vi| {
                    const ov = self.visits[vi];
                    const nv = new_visits[vi];
                    if (nv.cap == ov.cap) {
                        const bytes: u64 = @intCast(ov.cap * KV * 2);
                        enc.copyBuffer(&self.kv_cache_buf, old_base + ov.k_cache_off, &new_kv, new_base + nv.k_cache_off, bytes);
                        enc.copyBuffer(&self.kv_cache_buf, old_base + ov.v_cache_off, &new_kv, new_base + nv.v_cache_off, bytes);
                    } else {
                        // Since `ensureKvCap` runs before writing past `ov.cap`, `[0..ov.cap)` is unwrapped!
                        const old_head_bytes: u64 = @intCast(ov.cap * head_dim * 2);
                        const new_head_bytes: u64 = @intCast(nv.cap * head_dim * 2);
                        for (0..num_kv_heads) |kh| {
                            enc.copyBuffer(
                                &self.kv_cache_buf,
                                old_base + ov.k_cache_off + @as(u64, kh) * old_head_bytes,
                                &new_kv,
                                new_base + nv.k_cache_off + @as(u64, kh) * new_head_bytes,
                                old_head_bytes,
                            );
                            enc.copyBuffer(
                                &self.kv_cache_buf,
                                old_base + ov.v_cache_off + @as(u64, kh) * old_head_bytes,
                                &new_kv,
                                new_base + nv.v_cache_off + @as(u64, kh) * new_head_bytes,
                                old_head_bytes,
                            );
                        }
                    }
                }
            }
            enc.blitBarrier();
            enc.end();
            _ = try cmd.commitAndWait(null, "kv_cache_grow");
        }

        self.invalidateDecodeCb();
        self.kv_cache_buf.deinit();
        self.kv_cache_buf = new_kv;
        @memcpy(self.visits, new_visits);
        self.kv_slot_bytes = new_kv_slot_bytes;
        self.kv_global_cap = new_global_cap;
        self.kv_sliding_cap = new_sliding_cap;
        self.sliding_cap = new_sliding_cap;
        self.sliding_slack = new_sliding_cap -| self.cfg.sliding_window_size;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    /// Lazily allocates/grows `sconv_snap_buf` (`0 -> 1 -> 2 -> 4 -> 6 -> 8` slots)
    /// only when speculative verification runs.
    fn ensureSconvSnapBuf(self: *Inkling2Session, min_slots: usize) !void {
        const clamped = @min(min_slots, MAX_SPEC_BATCH_SLOTS);
        if (clamped <= self.sconv_snap_slots_cap) return;
        const target: usize = if (clamped <= 1)
            1
        else if (clamped <= 2)
            2
        else if (clamped <= 4)
            4
        else if (clamped <= 6)
            6
        else
            MAX_SPEC_BATCH_SLOTS;

        const new_bytes: usize = @intCast(self.sconv_snap_slot_bytes * target);
        var new_snap = try Buffer.initWithTier(self.device, new_bytes, .private, .long_lived);
        errdefer new_snap.deinit();
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);

        if (self.sconv_snap_slots_cap > 0) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            enc.copyBuffer(&self.sconv_snap_buf, 0, &new_snap, 0, self.sconv_snap_slot_bytes * @as(u64, self.sconv_snap_slots_cap));
            enc.blitBarrier();
            enc.end();
            _ = try cmd.commitAndWait(null, "sconv_snap_grow");
        }

        self.invalidateDecodeCb();
        self.sconv_snap_buf.deinit();
        self.sconv_snap_buf = new_snap;
        self.sconv_snap_slots_cap = target;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    /// Scoped transient prefill scratch guard: when a prefill chunk needs `> INITIAL_BATCH_CHUNK`
    /// tokens, allocates temporary `.private .transient` scratch/taps buffers and swaps them into
    /// `self` for the duration of prefill, then restores the persistent 256-token decode scratch
    /// on `release()` WITHOUT invalidating reusable decode/verify/batch Metal 4 CB caches!
    const PrefillScratchGuard = struct {
        active: bool = false,
        saved_scratch: ScratchLayout = undefined,
        saved_scratch_buf: Buffer = undefined,
        saved_taps_buf: ?Buffer = null,
        saved_chunk_cap: usize = 0,

        fn release(self: *PrefillScratchGuard, sess: *Inkling2Session) void {
            if (!self.active) return;
            self.active = false;
            var tmp_scratch_buf = sess.scratch_buf;
            var tmp_taps_buf = sess.taps_buf;
            sess.scratch = self.saved_scratch;
            sess.scratch_buf = self.saved_scratch_buf;
            sess.taps_buf = self.saved_taps_buf;
            sess.scratch_chunk_cap = self.saved_chunk_cap;
            tmp_scratch_buf.deinit();
            if (tmp_taps_buf) |*tb| tb.deinit();
            metal.c_abi.refract_metal_device_flush_residency(sess.device.handle);
        }
    };

    fn acquirePrefillScratch(self: *Inkling2Session, needed: usize) !PrefillScratchGuard {
        const target = @min(self.max_chunk_cap, needed);
        if (target <= self.scratch_chunk_cap) return .{};
        const new_cap: usize = if (target <= MID_BATCH_CHUNK)
            MID_BATCH_CHUNK
        else if (target <= 2048)
            2048
        else if (target <= LARGE_BATCH_CHUNK)
            LARGE_BATCH_CHUNK
        else
            self.max_chunk_cap;
        const H = self.cfg.hidden_size;

        // Flush any deferred drafter tap ingests before temporarily swapping `taps_buf`.
        try self.flushAllPendingDsparkIngestsStandalone();

        const new_scratch = self.scratch.resized(self.cfg, new_cap);
        var new_scratch_buf = try Buffer.initWithTier(self.device, @max(new_scratch.total_bytes, 64), .private, .transient);
        errdefer new_scratch_buf.deinit();

        var new_taps: ?Buffer = null;
        if (self.taps_buf != null and self.taps_count > 0) {
            new_taps = try Buffer.initWithTier(self.device, self.taps_count * new_cap * H * 4, .private, .transient);
        }
        errdefer if (new_taps) |*tb| tb.deinit();

        const guard = PrefillScratchGuard{
            .active = true,
            .saved_scratch = self.scratch,
            .saved_scratch_buf = self.scratch_buf,
            .saved_taps_buf = self.taps_buf,
            .saved_chunk_cap = self.scratch_chunk_cap,
        };
        self.scratch = new_scratch;
        self.scratch_buf = new_scratch_buf;
        self.taps_buf = new_taps;
        self.scratch_chunk_cap = new_cap;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
        return guard;
    }

    const PreloadedEmbGuard = struct {
        active: bool = false,
        saved_buf: Buffer = undefined,
        saved_cap: usize = 0,

        fn release(self: *PreloadedEmbGuard, sess: *Inkling2Session) void {
            if (!self.active) return;
            self.active = false;
            var tmp = sess.preloaded_emb_buf;
            sess.preloaded_emb_buf = self.saved_buf;
            sess.preloaded_emb_cap = self.saved_cap;
            tmp.deinit();
            metal.c_abi.refract_metal_device_flush_residency(sess.device.handle);
        }
    };

    fn acquirePreloadedEmb(self: *Inkling2Session, needed: usize) !PreloadedEmbGuard {
        if (needed <= self.preloaded_emb_cap) return .{};
        const new_cap = @max(needed, INITIAL_BATCH_CHUNK);
        var new_preloaded = try Buffer.initWithTier(self.device, new_cap * self.cfg.hidden_size * 4, .shared, .transient);
        errdefer new_preloaded.deinit();
        const guard = PreloadedEmbGuard{
            .active = true,
            .saved_buf = self.preloaded_emb_buf,
            .saved_cap = self.preloaded_emb_cap,
        };
        self.preloaded_emb_buf = new_preloaded;
        self.preloaded_emb_cap = new_cap;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
        return guard;
    }

    /// Lazily grows transient `scratch_buf` and `taps_buf` in steps (`256 -> 1024 -> 2048 -> ...`).
    /// Uses `.transient` residency tier so large prefill arenas are never pinned in `long_rset`.
    fn ensureScratchChunkCap(self: *Inkling2Session, needed: usize) !void {
        const target = @min(self.max_chunk_cap, needed);
        if (target <= self.scratch_chunk_cap) return;
        const new_cap: usize = if (target <= MID_BATCH_CHUNK)
            MID_BATCH_CHUNK
        else if (target <= 2048)
            2048
        else if (target <= LARGE_BATCH_CHUNK)
            LARGE_BATCH_CHUNK
        else
            self.max_chunk_cap;
        const H = self.cfg.hidden_size;

        // Flush any deferred DSpark tap ingests across all slots before freeing old `taps_buf`.
        try self.flushAllPendingDsparkIngestsStandalone();

        const new_scratch = self.scratch.resized(self.cfg, new_cap);
        var new_scratch_buf = try Buffer.initWithTier(self.device, @max(new_scratch.total_bytes, 64), .private, .transient);
        errdefer new_scratch_buf.deinit();

        var new_taps: ?Buffer = null;
        if (self.taps_buf != null and self.taps_count > 0) {
            new_taps = try Buffer.initWithTier(self.device, self.taps_count * new_cap * H * 4, .private, .transient);
        }
        errdefer if (new_taps) |*tb| tb.deinit();

        self.invalidateDecodeCb();
        self.scratch_buf.deinit();
        if (self.taps_buf) |*old_taps| old_taps.deinit();

        self.scratch = new_scratch;
        self.scratch_buf = new_scratch_buf;
        self.taps_buf = new_taps;
        self.scratch_chunk_cap = new_cap;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    fn ensurePreloadedEmbCap(self: *Inkling2Session, needed: usize) !void {
        if (needed <= self.preloaded_emb_cap) return;
        const new_cap = @max(needed, INITIAL_BATCH_CHUNK);
        var new_preloaded = try Buffer.initWithTier(self.device, new_cap * self.cfg.hidden_size * 4, .shared, .transient);
        errdefer new_preloaded.deinit();
        self.invalidateDecodeCb();
        self.preloaded_emb_buf.deinit();
        self.preloaded_emb_buf = new_preloaded;
        self.preloaded_emb_cap = new_cap;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    /// Releases large `>= 1024`-token transient prefill scratch/taps/preloaded_emb buffers back to
    /// `INITIAL_BATCH_CHUNK` (256 tokens) once prefill finishes, returning hundreds of MB to macOS.
    fn shrinkScratchToDecodeCap(self: *Inkling2Session) !void {
        const shrink_scratch = (self.scratch_chunk_cap > INITIAL_BATCH_CHUNK);
        const shrink_preloaded = (self.preloaded_emb_cap > INITIAL_BATCH_CHUNK);
        if (!shrink_scratch and !shrink_preloaded) return;

        const M = INITIAL_BATCH_CHUNK;
        const H = self.cfg.hidden_size;

        if (shrink_scratch) {
            try self.flushAllPendingDsparkIngestsStandalone();
            const new_scratch = self.scratch.resized(self.cfg, M);
            var new_scratch_buf = try Buffer.initWithTier(self.device, @max(new_scratch.total_bytes, 64), .private, .transient);
            errdefer new_scratch_buf.deinit();

            var new_taps: ?Buffer = null;
            if (self.taps_buf != null and self.taps_count > 0) {
                new_taps = try Buffer.initWithTier(self.device, self.taps_count * M * H * 4, .private, .transient);
            }
            errdefer if (new_taps) |*tb| tb.deinit();

            self.invalidateDecodeCb();
            self.scratch_buf.deinit();
            if (self.taps_buf) |*old_taps| old_taps.deinit();
            self.scratch = new_scratch;
            self.scratch_buf = new_scratch_buf;
            self.taps_buf = new_taps;
            self.scratch_chunk_cap = M;
        }

        if (shrink_preloaded) {
            var new_preloaded = try Buffer.initWithTier(self.device, M * H * 4, .shared, .transient);
            errdefer new_preloaded.deinit();
            self.invalidateDecodeCb();
            self.preloaded_emb_buf.deinit();
            self.preloaded_emb_buf = new_preloaded;
            self.preloaded_emb_cap = M;
        }

        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    /// Retained as a no-op for API compatibility; prefill scratch grows lazily on demand and shrinks
    /// back to `INITIAL_BATCH_CHUNK` after prefill so idle servers do not wire 2+ GB of scratch.
    pub fn warmScratchChunkCap(self: *Inkling2Session) !void {
        _ = self;
    }

    /// Lazily upgrades KV + ShortConv arenas in steps (`1 -> 2 -> 6 -> 8`), preserving all live
    /// slots via a 1-shot GPU copy.
    fn ensureBatchPool(self: *Inkling2Session, min_slots: usize) !void {
        const target_slots: usize = if (min_slots <= 2)
            2
        else if (min_slots <= 6)
            6
        else
            session_module.MAX_BATCH_SLOTS;
        if (target_slots <= self.batch_slots_cap) return;

        const new_slots_cap = target_slots;
        const new_kv_bytes: usize = @intCast(self.kv_slot_bytes * new_slots_cap);
        const new_sc_bytes: usize = @intCast(self.sconv_slot_bytes * new_slots_cap);

        var new_kv = try Buffer.initWithTier(self.device, new_kv_bytes, .private, .long_lived);
        errdefer new_kv.deinit();
        var new_sc = try Buffer.initWithTier(self.device, new_sc_bytes, .private, .long_lived);
        errdefer new_sc.deinit();
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);

        // Preserve all live slots' KV + ShortConv contents via 1-shot GPU copy
        {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            const live_slots: u64 = @intCast(self.batch_slots_cap);
            enc.copyBuffer(&self.kv_cache_buf, 0, &new_kv, 0, self.kv_slot_bytes * live_slots);
            enc.copyBuffer(&self.sconv_buf, 0, &new_sc, 0, self.sconv_slot_bytes * live_slots);
            enc.blitBarrier();
            enc.end();
            _ = try cmd.commitAndWait(null, "batch_pool_upgrade");
        }

        self.invalidateDecodeCb();
        self.kv_cache_buf.deinit();
        self.sconv_buf.deinit();
        self.kv_cache_buf = new_kv;
        self.sconv_buf = new_sc;
        self.batch_slots_cap = new_slots_cap;
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    fn slotSuffix(self: *Inkling2Session, slot: usize) ?*generation.AdaptiveSuffixDrafter {
        if (slot == 0) return &self.suffix;
        if (slot < MAX_SPEC_BATCH_SLOTS) return &self.slot_suffix[slot - 1];
        return null;
    }

    fn effectiveChunkCapForPos(self: *const Inkling2Session, abs_pos: usize, chunk_cap: usize) usize {
        return computeEffectiveChunkCap(abs_pos, chunk_cap, self.max_seq, self.sliding_cap, self.sliding_slack);
    }

    fn computeEffectiveChunkCap(abs_pos: usize, chunk_cap: usize, max_seq: usize, sliding_cap: usize, sliding_slack: usize) usize {
        if (sliding_cap >= max_seq or sliding_slack == 0) return chunk_cap;
        if (abs_pos == 0) return @min(chunk_cap, sliding_cap);
        return @min(chunk_cap, sliding_slack);
    }

    fn canUseBf16GraphCommonFor(
        cfg: Inkling2Config,
        k: *const Inkling2KernelLib,
        weights: *const Inkling2MetalWeights,
    ) bool {
        const H = cfg.hidden_size;
        const E = cfg.n_routed_experts;
        if ((H % 8 != 0) or H > 4096 or E > 256 or cfg.head_dim != 128 or cfg.d_rel > 16) return false;
        for (weights.layers) |L| {
            if (L.w13.format != .nvfp4 and L.w13.format != .mxfp8) return false;
        }
        const has_emb_bf16 = if (weights.embed_is_a8g64)
            k.embed_lookup_rms_norm_bf16out_a8g64 != null
        else
            k.embed_lookup_rms_norm_bf16out != null;
        return has_emb_bf16 and
            k.rms_norm_bf16_io != null and
            k.copy_bf16 != null and
            k.copy_bf16_to_f32 != null and
            k.block_attn_residual_multi_bf16_io != null and
            k.block_attn_residual_multi_bf16in != null and
            k.message_gate_prep_down_bf16in != null and
            k.message_gate_prep_down_smallm_bf16in != null and
            k.message_gate_combine_nax_bf16_io != null and
            k.moe_weighted_reduce_bf16_io != null;
    }

    fn canUseBf16GraphForwardFor(
        cfg: Inkling2Config,
        k: *const Inkling2KernelLib,
        weights: *const Inkling2MetalWeights,
        m: usize,
    ) bool {
        if (!canUseBf16GraphCommonFor(cfg, k, weights)) return false;
        if (m == 0) return false;
        const H = cfg.hidden_size;
        const KV = cfg.kvDim();
        const E = cfg.n_routed_experts;
        if (!k.hasBf16LinearFused4IoForM(@intCast(m)) or
            !k.hasBf16LinearIoForM(@intCast(m), @intCast(KV)) or
            !k.hasBf16LinearIoForM(@intCast(m), @intCast(H)) or
            !k.hasBf16LinearForM(@intCast(m), @intCast(E)))
        {
            return false;
        }
        if (k.prepare_qr_heads_posbuf_bf16_io == null or
            k.kv_short_conv_prep_append_bf16in == null or
            k.short_conv_seq_fused_bf16_io == null)
        {
            return false;
        }
        if (m == 1) {
            return k.inkling2_sdpa_decode_gqa_splitk_bf16_io != null and
                k.inkling2_sdpa_splitk_combine_bf16_io != null and
                k.nvfp4_moe_gate_up_swiglu_bf16in != null and
                k.nvfp4_moe_down_combine_bf16out != null and
                k.mxfp8_moe_gate_up_swiglu_bf16in != null and
                k.mxfp8_moe_down_combine_bf16out != null;
        }
        const use_verify = m >= 4 and m <= 16 and k.inkling2_sdpa_verify_gqa_splitk_bf16_io != null;
        if (m >= 16 and !use_verify) {
            if (k.inkling2_sdpa_prefill_flash_bf16_io == null or k.inkling2_sdpa_prefill_flash_gqa_bf16_io == null) return false;
        } else {
            if (!use_verify and k.inkling2_sdpa_decode_gqa_splitk_bf16_io == null) return false;
            if (k.inkling2_sdpa_splitk_combine_bf16_io == null) return false;
        }
        if (m >= 32 and (k.kv_short_conv_prep_append_prefill_bf16in == null or k.short_conv_seq_prefill_bf16_io == null)) return false;
        if (m >= 64) {
            return k.moe_group_tokens_prefill != null and
                k.moe_gather_bf16_to_half != null and
                k.moe_gather_bf16_to_bf16 != null and
                k.nvfp4_moe_grouped_w13_dirx != null and
                k.nvfp4_moe_grouped_w2_dirx_bf16out != null and
                k.mxfp8_moe_grouped_w13_dirx != null and
                k.mxfp8_moe_grouped_w2_dirx_bf16out != null;
        }
        return k.moe_group_tokens_v8 != null and
            k.nvfp4_moe_grouped_w13_v8_bf16in != null and
            k.nvfp4_moe_grouped_w2_v8_bf16out != null and
            k.mxfp8_moe_grouped_w13_v8_bf16in != null and
            k.mxfp8_moe_grouped_w2_v8_bf16out != null;
    }

    fn canUseBf16ArenaFor(
        cfg: Inkling2Config,
        k: *const Inkling2KernelLib,
        weights: *const Inkling2MetalWeights,
    ) bool {
        return canUseBf16GraphForwardFor(cfg, k, weights, 64) and
            canUseBf16GraphForwardFor(cfg, k, weights, 256) and
            k.message_gate_prep_down_f32 != null and
            k.message_gate_prep_down_smallm_f32 != null;
    }

    fn canUseBf16GraphForward(self: *const Inkling2Session, m: usize) bool {
        return canUseBf16GraphForwardFor(self.cfg, self.kernels, self.weights, m);
    }

    fn canUseBf16GraphBatched(self: *const Inkling2Session, m: usize) bool {
        const k = self.kernels;
        const cfg = self.cfg;
        if (!canUseBf16GraphCommonFor(cfg, k, self.weights)) return false;
        if (m < 2 or m > 16) return false;
        const H = cfg.hidden_size;
        const KV = cfg.kvDim();
        const E = cfg.n_routed_experts;
        return k.hasBf16LinearFused4IoForM(@intCast(m)) and
            k.hasBf16LinearIoForM(@intCast(m), @intCast(KV)) and
            k.hasBf16LinearIoForM(@intCast(m), @intCast(H)) and
            k.hasBf16LinearForM(@intCast(m), @intCast(E)) and
            k.prepare_qr_heads_batched_bf16_io != null and
            k.kv_short_conv_prep_append_batched_bf16in != null and
            k.short_conv_seq_fused_batched_bf16_io != null and
            k.inkling2_sdpa_decode_gqa_splitk_batched_bf16_io != null and
            k.inkling2_sdpa_splitk_combine_bf16_io != null and
            k.moe_group_tokens_v8 != null and
            k.nvfp4_moe_grouped_w13_v8_bf16in != null and
            k.nvfp4_moe_grouped_w2_v8_bf16out != null and
            k.mxfp8_moe_grouped_w13_v8_bf16in != null and
            k.mxfp8_moe_grouped_w2_v8_bf16out != null;
    }

    fn canUseBf16GraphBatchedSpec(self: *const Inkling2Session, m_total: usize) bool {
        const k = self.kernels;
        const cfg = self.cfg;
        if (!canUseBf16GraphCommonFor(cfg, k, self.weights)) return false;
        if (m_total < 2 or m_total > 16) return false;
        const H = cfg.hidden_size;
        const KV = cfg.kvDim();
        const E = cfg.n_routed_experts;
        return k.hasBf16LinearFused4IoForM(@intCast(m_total)) and
            k.hasBf16LinearIoForM(@intCast(m_total), @intCast(KV)) and
            k.hasBf16LinearIoForM(@intCast(m_total), @intCast(H)) and
            k.hasBf16LinearForM(@intCast(m_total), @intCast(E)) and
            k.prepare_qr_heads_batched_bf16_io != null and
            k.kv_short_conv_prep_append_batched_spec_bf16in != null and
            k.short_conv_seq_fused_batched_spec_bf16_io != null and
            (k.inkling2_sdpa_verify_gqa_splitk_batched_bf16_io != null or
                k.inkling2_sdpa_decode_gqa_splitk_batched_bf16_io != null) and
            k.inkling2_sdpa_splitk_combine_bf16_io != null and
            k.moe_group_tokens_v8 != null and
            k.nvfp4_moe_grouped_w13_v8_bf16in != null and
            k.nvfp4_moe_grouped_w2_v8_bf16out != null and
            k.mxfp8_moe_grouped_w13_v8_bf16in != null and
            k.mxfp8_moe_grouped_w2_v8_bf16out != null;
    }

    fn canUseBf16AttnAct(self: *const Inkling2Session, m: usize) bool {
        const cfg = self.cfg;
        const H = cfg.hidden_size;
        const KV = cfg.kvDim();
        if (m < 2 or (H % 8 != 0) or H > 4096) return false;
        if (self.kernels.block_attn_residual_multi_bf16out == null or self.kernels.rms_norm_f32_to_bf16 == null) return false;
        return self.kernels.hasBf16LinearFused4ForM(@intCast(m)) and
            self.kernels.hasBf16LinearForM(@intCast(m), @intCast(KV));
    }

    fn canUseBf16MlpAct(self: *const Inkling2Session, L: *const weights_mod.LayerOffsets, m: usize) bool {
        const cfg = self.cfg;
        const H = cfg.hidden_size;
        const E = cfg.n_routed_experts;
        if (m < 2 or (H % 8 != 0) or H > 4096 or E > 256) return false;
        if (self.kernels.block_attn_residual_multi_bf16out == null or self.kernels.rms_norm_f32_to_bf16 == null) return false;
        if (!self.kernels.hasBf16LinearForM(@intCast(m), @intCast(E))) return false;
        if (m >= 64) {
            if (L.w13.format == .nvfp4) {
                return self.kernels.moe_group_tokens_prefill != null and
                    self.kernels.moe_gather_bf16_to_half != null and
                    self.kernels.nvfp4_moe_grouped_w13_dirx != null and
                    self.kernels.nvfp4_moe_grouped_w2_dirx != null;
            }
            if (L.w13.format == .mxfp8) {
                return self.kernels.moe_group_tokens_prefill != null and
                    self.kernels.moe_gather_bf16_to_bf16 != null and
                    self.kernels.mxfp8_moe_grouped_w13_dirx != null and
                    self.kernels.mxfp8_moe_grouped_w2_dirx != null;
            }
            return false;
        }
        if (m <= 16) {
            if (L.w13.format == .nvfp4) {
                return self.kernels.moe_group_tokens_v8 != null and
                    self.kernels.nvfp4_moe_grouped_w13_v8_bf16in != null and
                    self.kernels.nvfp4_moe_grouped_w2_v8 != null;
            }
            if (L.w13.format == .mxfp8) {
                return self.kernels.moe_group_tokens_v8 != null and
                    self.kernels.mxfp8_moe_grouped_w13_v8_bf16in != null and
                    self.kernels.mxfp8_moe_grouped_w2_v8 != null;
            }
        }
        return false;
    }

    fn ensureVisionEncoder(self: *Inkling2Session) !*vision_mod.VisionEncoder {
        if (self.vision_enc == null) {
            const vw = if (self.weights.vision) |*v| v else return error.InvalidConfig;
            self.vision_enc = try vision_mod.VisionEncoder.init(
                self.allocator,
                self.device,
                self.kernels,
                vw,
                self.cfg.vision,
            );
        }
        return &self.vision_enc.?;
    }

    /// Fast 1-CB GPU vision encoder from raw compressed image bytes (PNG/JPEG/HEIC/WebP) with 8-entry LRU cache.
    pub fn encodeImageBytes(self: *Inkling2Session, alloc: std.mem.Allocator, raw_bytes: []const u8) !vision_mod.EncodedImage {
        const ve = try self.ensureVisionEncoder();
        return ve.encodeBytes(alloc, raw_bytes);
    }

    /// Fast 1-CB GPU vision encoder from a decoded RGBA8 view with CoreGraphics SIMD resize & 8-entry LRU cache.
    pub fn encodeImageRgba(self: *Inkling2Session, alloc: std.mem.Allocator, img: vision_io.RgbaImageView) !vision_mod.EncodedImage {
        const ve = try self.ensureVisionEncoder();
        return ve.encodeRgba(alloc, img);
    }

    pub fn reset(self: *Inkling2Session) !void {
        self.pos = 0;
        self.sconv_needs_zero = true;
        self.setSlotConvRollback(0, -1);
        self.sconv_snap_parity[0] = 0;
        self.last_snap_base[0] = 0;
        self.clearSlotPendingDspark(0);
        self.invalidateSlotPrefixCache(0);
        if (self.dflash2) |*df| df.reset();
        if (self.dspark) |*d| d.reset();
        self.suffix.resetAll();
    }

    /// Warms Metal 4 GPU residency, page tables, active drafter lazy weight caches, and 48-visit
    /// compute pipelines via a single dummy token pass, then resets all session state back to clean.
    pub fn warmupGpuState(self: *Inkling2Session, draft_mode: DraftMode) !void {
        switch (draft_mode) {
            .dflash2 => {
                if (self.dflash2) |*df| try df.prewarmLazyQuant();
            },
            .dspark => {
                if (self.dspark) |*ds| try ds.prewarmLazyQuant();
            },
            .auto => {
                if (self.dflash2) |*df| {
                    try df.prewarmLazyQuant();
                } else if (self.dspark) |*ds| {
                    try ds.prewarmLazyQuant();
                }
            },
            .none, .suffix => {},
        }
        const dummy = [1]u32{0};
        try self.forwardChunk(&dummy, null, 1, false, false);
        try self.reset();
        metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    const PendingDsparkInfo = struct {
        row_off: usize,
        m: usize,
        start_pos: usize,
    };

    fn getSlotConvRollback(self: *const Inkling2Session, slot: usize) i32 {
        if (slot == 0) return self.pending_conv_rollback;
        return self.batch_slots[slot].pending_conv_rollback;
    }

    fn setSlotConvRollback(self: *Inkling2Session, slot: usize, idx: i32) void {
        self.batch_slots[slot].pending_conv_rollback = idx;
        if (slot == 0) self.pending_conv_rollback = idx;
    }

    fn getSlotPendingDspark(self: *const Inkling2Session, slot: usize) PendingDsparkInfo {
        if (slot == 0) {
            return .{
                .row_off = self.pending_dspark_row_off,
                .m = self.pending_dspark_m,
                .start_pos = self.pending_dspark_start_pos,
            };
        }
        const st = &self.batch_slots[slot];
        return .{
            .row_off = st.pending_dspark_row_off,
            .m = st.pending_dspark_m,
            .start_pos = st.pending_dspark_start_pos,
        };
    }

    fn setSlotPendingDspark(self: *Inkling2Session, slot: usize, row_off: usize, m: usize, start_pos: usize) void {
        self.batch_slots[slot].pending_dspark_row_off = row_off;
        self.batch_slots[slot].pending_dspark_m = m;
        self.batch_slots[slot].pending_dspark_start_pos = start_pos;
        if (slot == 0) {
            self.pending_dspark_row_off = row_off;
            self.pending_dspark_m = m;
            self.pending_dspark_start_pos = start_pos;
        }
    }

    fn clearSlotPendingDspark(self: *Inkling2Session, slot: usize) void {
        self.setSlotPendingDspark(slot, 0, 0, 0);
    }

    fn clearPendingDsparkIngest(self: *Inkling2Session) void {
        self.clearSlotPendingDspark(0);
    }

    fn hasAnyPendingDsparkIngest(self: *const Inkling2Session) bool {
        if (self.pending_dspark_m > 0) return true;
        for (1..MAX_SPEC_BATCH_SLOTS) |s| {
            if (self.batch_slots[s].pending_dspark_m > 0) return true;
        }
        return false;
    }

    fn slotDsparkLogicalCtxLen(self: *const Inkling2Session, slot: usize) usize {
        if (slot == 0 and self.dflash2 != null and self.dspark == null) {
            const p = self.getSlotPendingDspark(0);
            if (p.m > 0) return p.start_pos + p.m;
            return self.dflash2.?.ctx_len;
        }
        const d = self.dspark orelse return 0;
        const p = self.getSlotPendingDspark(slot);
        if (p.m > 0) return p.start_pos + p.m;
        if (comptime @hasDecl(DSparkSession, "slotCtxLen")) {
            return d.slotCtxLen(slot);
        }
        return if (slot == 0) d.ctx_len else 0;
    }

    fn slotDflash2LogicalCtxLen(self: *const Inkling2Session, slot: usize) usize {
        const df = self.dflash2 orelse return 0;
        const p = self.getSlotPendingDspark(slot);
        if (p.m > 0) return p.start_pos + p.m;
        return df.slotCtxLen(slot);
    }

    fn dflash2LogicalCtxLen(self: *const Inkling2Session) usize {
        return self.slotDflash2LogicalCtxLen(0);
    }

    fn dsparkLogicalCtxLen(self: *const Inkling2Session) usize {
        return self.slotDsparkLogicalCtxLen(0);
    }

    fn encodeFlushPendingDsparkIngestForSlot(self: *Inkling2Session, enc: *metal.ComputeEncoder, slot: usize) !bool {
        const p = self.getSlotPendingDspark(slot);
        if (p.m == 0) return false;
        self.clearSlotPendingDspark(slot);
        if (slot < dflash2_mod.MAX_DFLASH2_SLOTS and self.dflash2 != null and self.taps_buf != null and
            slot < self.dflash2.?.slots_cap and self.dflash2.?.slotCtxLen(slot) == p.start_pos)
        {
            try self.dflash2.?.encodeIngestTapsForSlot(enc, slot, &self.taps_buf.?, self.scratch_chunk_cap, p.row_off, p.m, p.start_pos);
            self.dflash2.?.setSlotCtxLen(slot, p.start_pos + p.m);
            if (slot == 0 and self.dspark != null and self.dspark.?.ctx_len == p.start_pos) {
                enc.memoryBarrier();
                try self.dspark.?.encodeIngestTapsForSlot(enc, 0, &self.taps_buf.?, self.scratch_chunk_cap, p.row_off, p.m, p.start_pos);
                self.dspark.?.ctx_len = p.start_pos + p.m;
            }
            return true;
        }
        if (slot < dspark_mod.MAX_DSPARK_SLOTS and self.dspark != null and self.taps_buf != null) {
            if (comptime @hasDecl(DSparkSession, "encodeIngestTapsForSlot")) {
                try self.dspark.?.encodeIngestTapsForSlot(enc, slot, &self.taps_buf.?, self.scratch_chunk_cap, p.row_off, p.m, p.start_pos);
                self.dspark.?.setSlotCtxLen(slot, p.start_pos + p.m);
                return true;
            } else if (slot == 0 and p.row_off == 0) {
                try self.dspark.?.encodeIngestTaps(enc, &self.taps_buf.?, self.scratch_chunk_cap, p.m, p.start_pos);
                self.dspark.?.ctx_len = p.start_pos + p.m;
                return true;
            }
        }
        return false;
    }

    fn encodeFlushAllPendingDsparkIngests(self: *Inkling2Session, enc: *metal.ComputeEncoder) !bool {
        var flushed_any = false;
        for (0..MAX_SPEC_BATCH_SLOTS) |s| {
            if (self.getSlotPendingDspark(s).m > 0) {
                if (flushed_any) enc.memoryBarrier();
                if (try self.encodeFlushPendingDsparkIngestForSlot(enc, s)) {
                    flushed_any = true;
                }
            }
        }
        return flushed_any;
    }

    fn encodeFlushPendingDsparkIngest(self: *Inkling2Session, enc: *metal.ComputeEncoder) !bool {
        return self.encodeFlushAllPendingDsparkIngests(enc);
    }

    fn flushAllPendingDsparkIngestsStandalone(self: *Inkling2Session) !void {
        if (!self.hasAnyPendingDsparkIngest()) return;
        if ((self.dspark == null and self.dflash2 == null) or self.taps_buf == null) {
            for (0..MAX_SPEC_BATCH_SLOTS) |s| self.clearSlotPendingDspark(s);
            return;
        }
        var max_end: usize = 0;
        for (0..MAX_SPEC_BATCH_SLOTS) |s| {
            const p = self.getSlotPendingDspark(s);
            if (p.m > 0) max_end = @max(max_end, p.start_pos + p.m);
        }
        if (max_end > 0) {
            if (self.dspark) |*d| try d.ensureKvCap(max_end);
            if (self.dflash2) |*df| try df.ensureKvCap(max_end);
        }
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        const did = try self.encodeFlushAllPendingDsparkIngests(&enc);
        enc.end();
        if (did) {
            _ = try cmd.commitAndWait(null, "dspark_ingest_flush");
        }
    }

    fn flushPendingDsparkIngestStandalone(self: *Inkling2Session) !void {
        try self.flushAllPendingDsparkIngestsStandalone();
    }

    /// Enqueues any pending deferred DSpark tap ingests asynchronously (non-blocking) onto the Metal 4
    /// command queue so the immediately following reusable verify/decode CB executes back-to-back on GPU
    /// (serialized by the Metal 4 queue shared event + queue barrier) with zero CPU sync bubble and zero
    /// verify CB re-encoding when Suffix drafts! Caller must `wait` + `deinit` the returned handle.
    fn flushPendingDsparkAsync(self: *Inkling2Session) !?metal.CommandBuffer {
        if (!self.hasAnyPendingDsparkIngest()) return null;
        if ((self.dspark == null and self.dflash2 == null) or self.taps_buf == null) {
            for (0..MAX_SPEC_BATCH_SLOTS) |s| self.clearSlotPendingDspark(s);
            return null;
        }
        var max_end: usize = 0;
        for (0..MAX_SPEC_BATCH_SLOTS) |s| {
            const p = self.getSlotPendingDspark(s);
            if (p.m > 0) max_end = @max(max_end, p.start_pos + p.m);
        }
        if (max_end > 0) {
            if (self.dspark) |*d| try d.ensureKvCap(max_end);
            if (self.dflash2) |*df| try df.ensureKvCap(max_end);
        }
        var cmd = try self.device.beginCommandBuffer();
        errdefer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        const did = try self.encodeFlushAllPendingDsparkIngests(&enc);
        enc.end();
        if (!did) {
            cmd.deinit();
            return null;
        }
        try cmd.commit();
        return cmd;
    }

    fn canUseRollbackBuf(self: *const Inkling2Session, m: usize) bool {
        if (m < 2 or m > 16) return false;
        if (!self.canUseBf16GraphForward(m)) return false;
        if (self.kernels.short_conv_seq_fused_bf16_io_rb == null) return false;
        if (m >= 4) {
            return self.kernels.kv_short_conv_prep_append_verify_bf16in_rb != null;
        }
        return self.kernels.kv_short_conv_prep_append_bf16in_rb != null;
    }

    fn hasInPassSconvCkptsForM(self: *const Inkling2Session, m: usize) bool {
        if (self.canUseBf16GraphForward(m)) {
            return self.kernels.sconv_save_ckpts_bf16in != null;
        }
        return self.kernels.sconv_save_ckpts_f32in != null;
    }

    fn hasInPassSconvCkptsForPrefill(self: *const Inkling2Session) bool {
        return self.hasInPassSconvCkptsForM(64);
    }

    fn touchSlotTick(self: *Inkling2Session, slot: usize) void {
        self.slot_cache_tick += 1;
        self.slot_last_used_tick[slot] = self.slot_cache_tick;
    }

    fn slotCachedSlice(self: *const Inkling2Session, slot: usize) []const u32 {
        if (slot == 0) return self.cached_tokens[0..self.cached_len];
        const m = &self.slot_prefix_meta[slot];
        return m.tokens.items[0..@min(m.cached_len, m.tokens.items.len)];
    }

    fn slotCachedLen(self: *const Inkling2Session, slot: usize) usize {
        if (slot == 0) return self.cached_len;
        return self.slot_prefix_meta[slot].cached_len;
    }

    fn slotCachedDsparkLen(self: *const Inkling2Session, slot: usize) usize {
        if (slot == 0) return self.cached_dspark_len;
        return self.slot_prefix_meta[slot].cached_dspark_len;
    }

    fn slotCachedHadImages(self: *const Inkling2Session, slot: usize) bool {
        if (slot == 0) return self.cached_had_images;
        return self.slot_prefix_meta[slot].had_images;
    }

    fn slotCachedImageHash(self: *const Inkling2Session, slot: usize) u64 {
        if (slot == 0) return self.cached_image_hash;
        return self.slot_prefix_meta[slot].image_hash;
    }

    fn slotMaxWrittenPos(self: *const Inkling2Session, slot: usize) usize {
        if (slot == 0) return self.max_written_pos;
        return self.slot_prefix_meta[slot].max_written_pos;
    }

    fn setSlotMaxWrittenPos(self: *Inkling2Session, slot: usize, pos: usize) void {
        if (slot == 0) {
            if (pos > self.max_written_pos) self.max_written_pos = pos;
        } else {
            if (pos > self.slot_prefix_meta[slot].max_written_pos) {
                self.slot_prefix_meta[slot].max_written_pos = pos;
            }
        }
    }

    fn setSlotCachedDsparkLen(self: *Inkling2Session, slot: usize, dspark_len: usize) void {
        if (slot == 0) {
            self.cached_dspark_len = dspark_len;
        } else {
            self.slot_prefix_meta[slot].cached_dspark_len = dspark_len;
        }
    }

    fn setSlotCachedState(
        self: *Inkling2Session,
        slot: usize,
        tokens: []const u32,
        dspark_len: usize,
        had_images: bool,
        image_hash: u64,
    ) !void {
        if (slot == 0) {
            @memcpy(self.cached_tokens[0..tokens.len], tokens);
            self.cached_len = tokens.len;
            self.cached_dspark_len = dspark_len;
            self.cached_had_images = had_images;
            self.cached_image_hash = if (had_images) image_hash else 0;
        } else {
            const m = &self.slot_prefix_meta[slot];
            m.tokens.clearRetainingCapacity();
            try m.tokens.appendSlice(self.allocator, tokens);
            m.cached_len = tokens.len;
            m.cached_dspark_len = dspark_len;
            m.had_images = had_images;
            m.image_hash = if (had_images) image_hash else 0;
        }
        self.touchSlotTick(slot);
    }

    fn appendSlotCachedTokens(self: *Inkling2Session, slot: usize, expected_base: usize, new_toks: []const u32) void {
        if (new_toks.len == 0) return;
        const new_len = expected_base + new_toks.len;
        if (new_len > self.max_seq) return;
        if (slot == 0) {
            if (self.cached_len != expected_base) return;
            @memcpy(self.cached_tokens[expected_base..new_len], new_toks);
            self.cached_len = new_len;
        } else {
            const m = &self.slot_prefix_meta[slot];
            if (m.cached_len != expected_base) return;
            m.tokens.items.len = @min(m.tokens.items.len, expected_base);
            m.tokens.appendSlice(self.allocator, new_toks) catch return;
            m.cached_len = new_len;
        }
    }

    fn clampSlotCachedLen(self: *Inkling2Session, slot: usize, max_len: usize) void {
        if (slot == 0) {
            if (self.cached_len > max_len) self.cached_len = max_len;
            if (self.cached_dspark_len > self.cached_len) self.cached_dspark_len = self.cached_len;
        } else {
            const m = &self.slot_prefix_meta[slot];
            if (m.cached_len > max_len) m.cached_len = max_len;
            if (m.tokens.items.len > m.cached_len) m.tokens.items.len = m.cached_len;
            if (m.cached_dspark_len > m.cached_len) m.cached_dspark_len = m.cached_len;
        }
    }

    fn invalidateSlotCheckpointsAbove(self: *Inkling2Session, slot: usize, max_pos: usize) void {
        const owner: u8 = @intCast(slot);
        for (&self.prefix_ckpts) |*c| {
            if (c.valid and c.owner_slot == owner and c.pos > max_pos) c.valid = false;
        }
    }

    fn invalidateSlotPrefixCache(self: *Inkling2Session, slot: usize) void {
        const owner: u8 = @intCast(slot);
        for (&self.prefix_ckpts) |*c| {
            if (c.valid and c.owner_slot == owner) c.valid = false;
        }
        if (slot == 0) {
            self.cached_len = 0;
            self.cached_dspark_len = 0;
            self.cached_had_images = false;
            self.cached_image_hash = 0;
            self.max_written_pos = 0;
        } else {
            const m = &self.slot_prefix_meta[slot];
            m.tokens.clearRetainingCapacity();
            m.cached_len = 0;
            m.cached_dspark_len = 0;
            m.had_images = false;
            m.image_hash = 0;
            m.max_written_pos = 0;
        }
    }

    fn invalidatePrefixCache(self: *Inkling2Session) void {
        for (0..session_module.MAX_BATCH_SLOTS) |s| {
            self.invalidateSlotPrefixCache(s);
        }
        self.prefix_ckpt_next_slot = 0;
    }

    /// Configures a headroom-aware GPU byte budget for the hybrid KV+ShortConv prefix cache pools.
    /// Passing `0` disables prefix checkpoint pool allocation and frees any allocated pools.
    pub fn setPrefixCacheBudgetBytes(self: *Inkling2Session, budget_bytes: ?u64) void {
        self.prefix_cache_budget_bytes = budget_bytes;
        const h_bytes: u64 = @intCast(self.cfg.hidden_size * 4);
        const per_slot_bytes: u64 = self.sconv_slot_bytes + h_bytes * (if (self.dspark != null) @as(u64, 2) else 1);
        const new_max: usize = if (budget_bytes) |b|
            @min(MAX_PREFIX_CHECKPOINTS, @as(usize, @intCast(b / @max(per_slot_bytes, 1))))
        else
            MAX_PREFIX_CHECKPOINTS;
        self.prefix_ckpt_max_slots = new_max;
        if (new_max == 0) {
            self.invalidatePrefixCache();
            if (self.prefix_sconv_pool) |*p| {
                p.deinit();
                self.prefix_sconv_pool = null;
            }
            if (self.prefix_final_h_pool) |*p| {
                p.deinit();
                self.prefix_final_h_pool = null;
            }
            if (self.prefix_dspark_newest_pool) |*p| {
                p.deinit();
                self.prefix_dspark_newest_pool = null;
            }
            self.prefix_pool_slots_cap = 0;
        } else {
            for (&self.prefix_ckpts) |*c| {
                if (c.valid and c.slot >= new_max) c.valid = false;
            }
        }
    }

    pub fn prefixCacheGpuBytes(self: *const Inkling2Session) u64 {
        var total: u64 = 0;
        if (self.prefix_sconv_pool) |*p| total += p.logical_bytes;
        if (self.prefix_final_h_pool) |*p| total += p.logical_bytes;
        if (self.prefix_dspark_newest_pool) |*p| total += p.logical_bytes;
        return total;
    }

    pub fn prefixCacheEntries(self: *const Inkling2Session) usize {
        var n: usize = 0;
        for (self.prefix_ckpts) |c| {
            if (c.valid) n += 1;
        }
        return n;
    }

    fn ensurePrefixPools(self: *Inkling2Session) !void {
        const cap_slots = self.prefix_ckpt_max_slots;
        if (cap_slots == 0) return;
        var added = false;
        if (self.prefix_sconv_pool == null) {
            const slot_bytes: usize = @intCast(self.sconv_slot_bytes);
            self.prefix_sconv_pool = try Buffer.initWithTier(self.device, cap_slots * slot_bytes, .private, .long_lived);
            self.prefix_pool_slots_cap = cap_slots;
            added = true;
        }
        const pool_slots = if (self.prefix_pool_slots_cap > 0) self.prefix_pool_slots_cap else cap_slots;
        if (self.prefix_final_h_pool == null) {
            self.prefix_final_h_pool = try Buffer.initWithTier(self.device, pool_slots * self.cfg.hidden_size * 4, .private, .long_lived);
            added = true;
        }
        if (self.dspark != null and self.prefix_dspark_newest_pool == null) {
            self.prefix_dspark_newest_pool = try Buffer.initWithTier(self.device, pool_slots * self.cfg.hidden_size * 4, .private, .long_lived);
            added = true;
        }
        if (added) metal.c_abi.refract_metal_device_flush_residency(self.device.handle);
    }

    fn allocPrefixCheckpointSlotForOwner(
        self: *Inkling2Session,
        owner_slot: usize,
        token_pos: usize,
        has_final_h: bool,
        has_dspark_newest: bool,
        protected_slot: ?usize,
    ) usize {
        const owner: u8 = @intCast(owner_slot);
        const cap = @max(@as(usize, 1), @min(self.prefix_ckpt_max_slots, if (self.prefix_pool_slots_cap > 0) self.prefix_pool_slots_cap else MAX_PREFIX_CHECKPOINTS));
        var slot: usize = 0;
        var found = false;
        for (self.prefix_ckpts[0..cap], 0..) |c, i| {
            if (c.valid and c.owner_slot == owner and c.pos == token_pos) {
                slot = i;
                found = true;
                break;
            }
        }
        if (!found) {
            // Prefer an invalid (free) checkpoint slot first.
            for (self.prefix_ckpts[0..cap], 0..) |c, i| {
                if (!c.valid and (protected_slot == null or i != protected_slot.?)) {
                    slot = i;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            // Round-robin eviction skipping `protected_slot` AND protecting tip checkpoints
            // of other live/long-context slots so forks never evict the main conversation tip!
            var picked = false;
            var tries: usize = 0;
            while (tries < cap) : (tries += 1) {
                const cand = self.prefix_ckpt_next_slot % cap;
                self.prefix_ckpt_next_slot += 1;
                if (protected_slot) |ps| if (cap > 1 and cand == ps) continue;
                const ec = self.prefix_ckpts[cand];
                const is_other_tip = ec.valid and ec.owner_slot != owner and
                    ((self.slotCachedLen(ec.owner_slot) >= 1024 and ec.pos == self.slotCachedLen(ec.owner_slot)) or
                        self.slotCachedHadImages(ec.owner_slot));
                if (is_other_tip) continue;
                slot = cand;
                picked = true;
                break;
            }
            if (!picked) {
                slot = self.prefix_ckpt_next_slot % cap;
                self.prefix_ckpt_next_slot += 1;
                if (protected_slot) |ps| {
                    if (cap > 1 and slot == ps) {
                        slot = self.prefix_ckpt_next_slot % cap;
                        self.prefix_ckpt_next_slot += 1;
                    }
                }
            }
        }
        self.prefix_ckpts[slot] = .{
            .pos = token_pos,
            .slot = slot,
            .owner_slot = owner,
            .valid = true,
            .has_final_h = has_final_h,
            .has_dspark_newest = has_dspark_newest,
        };
        return slot;
    }

    fn allocPrefixCheckpointSlot(
        self: *Inkling2Session,
        token_pos: usize,
        has_final_h: bool,
        has_dspark_newest: bool,
        protected_slot: ?usize,
    ) usize {
        return self.allocPrefixCheckpointSlotForOwner(0, token_pos, has_final_h, has_dspark_newest, protected_slot);
    }

    /// Allocates or reuses a checkpoint slot in `prefix_sconv_pool` and encodes a GPU copy of `owner_slot`'s `sconv_buf`,
    /// optionally also snapshotting the 9 KB `final_h` vector and 9 KB `dspark.newest_buf` for 0-rem exact-match hits.
    fn encodeSavePrefixCheckpointForSlotWithProtected(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        owner_slot: usize,
        token_pos: usize,
        final_h_off: ?u64,
        save_dspark_newest: bool,
        protected_slot: ?usize,
    ) !void {
        if (token_pos == 0 or self.prefix_ckpt_max_slots == 0) return;
        try self.ensurePrefixPools();
        if (self.prefix_sconv_pool == null) return;
        const pool = &self.prefix_sconv_pool.?;
        const slot_bytes = self.sconv_slot_bytes;
        const h_bytes: u64 = @intCast(self.cfg.hidden_size * 4);

        const save_fh = (final_h_off != null and self.prefix_final_h_pool != null);
        const save_ds = (owner_slot == 0 and save_dspark_newest and self.dspark != null and self.prefix_dspark_newest_pool != null);
        const slot = self.allocPrefixCheckpointSlotForOwner(owner_slot, token_pos, save_fh, save_ds, protected_slot);

        enc.blitBarrier();
        enc.copyBuffer(&self.sconv_buf, @as(u64, owner_slot) * slot_bytes, pool, @as(u64, slot) * slot_bytes, slot_bytes);
        if (save_fh) {
            enc.copyBuffer(&self.scratch_buf, final_h_off.?, &self.prefix_final_h_pool.?, @as(u64, slot) * h_bytes, h_bytes);
        }
        if (save_ds) {
            enc.copyBuffer(&self.dspark.?.newest_buf, 0, &self.prefix_dspark_newest_pool.?, @as(u64, slot) * h_bytes, h_bytes);
        }
        enc.blitBarrier();
    }

    fn encodeSavePrefixCheckpointWithProtected(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        token_pos: usize,
        final_h_off: ?u64,
        save_dspark_newest: bool,
        protected_slot: ?usize,
    ) !void {
        try self.encodeSavePrefixCheckpointForSlotWithProtected(enc, 0, token_pos, final_h_off, save_dspark_newest, protected_slot);
    }

    fn encodeSavePrefixCheckpoint(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        token_pos: usize,
        final_h_off: ?u64,
        save_dspark_newest: bool,
    ) !void {
        try self.encodeSavePrefixCheckpointWithProtected(enc, token_pos, final_h_off, save_dspark_newest, null);
    }

    /// Plans sorted, unique local token counts `k` (`3 <= k < chunk_len`) for in-pass ShortConv prefix
    /// checkpoints inside a single full prefill chunk `[abs_pos .. abs_pos + chunk_len)`.
    /// Eliminates multi-chunk tail-splitting (`-81 to -86 ms`) while preserving <=128-tok tail granularity
    /// (for shared-Q & multi-turn prefix cache hits) and keeping total slots well within `MAX_PREFIX_CHECKPOINTS`.
    fn planInPassCheckpoints(
        abs_pos: usize,
        chunk_len: usize,
        total_len: usize,
        is_last: bool,
        out_tok_counts: *[MAX_PREFIX_CHECKPOINTS]u32,
    ) usize {
        if (total_len < 1024 or chunk_len < 256) return 0;
        const end_pos = abs_pos + chunk_len;
        var positions: [MAX_PREFIX_CHECKPOINTS]usize = @splat(0);
        var count: usize = 0;

        const max_for_chunk: usize = if (is_last) 12 else 6;

        // Helper closure-style insertion keeping sorted unique positions in `(abs_pos + 2, end_pos)`.
        const insertPos = struct {
            fn call(pos_arr: *[MAX_PREFIX_CHECKPOINTS]usize, cnt: *usize, limit: usize, a_pos: usize, e_pos: usize, p: usize) void {
                if (cnt.* >= limit) return;
                if (p <= a_pos + 2 or p >= e_pos) return;
                for (pos_arr[0..cnt.*]) |existing| {
                    if (existing == p) return;
                }
                pos_arr[cnt.*] = p;
                cnt.* += 1;
            }
        }.call;

        if (is_last) {
            // 1. Dense stride-128 tail coverage across the last 512 tokens (up to 4 checkpoints)
            var p = ((end_pos - 1) / 128) * 128;
            var added_tail: usize = 0;
            while (added_tail < 4 and p > abs_pos + 2) : (added_tail += 1) {
                insertPos(&positions, &count, max_for_chunk, abs_pos, end_pos, p);
                if (p < 128) break;
                p -= 128;
            }
            // 2. Stride-256 coverage across the preceding 1024 tokens (up to 4 checkpoints)
            const mid_start = if (end_pos > 512) ((end_pos - 512) / 256) * 256 else 0;
            var q = mid_start;
            var added_mid: usize = 0;
            while (added_mid < 4 and q > abs_pos + 2) : (added_mid += 1) {
                insertPos(&positions, &count, max_for_chunk, abs_pos, end_pos, q);
                if (q < 256) break;
                q -= 256;
            }
            // 3. Coarse stride across the rest of the chunk (512 for <=4k chunks, 1024 for >4k)
            const coarse_stride: usize = if (chunk_len <= 4096) 512 else 1024;
            var c = ((abs_pos / coarse_stride) + 1) * coarse_stride;
            while (c < end_pos and count < max_for_chunk) : (c += coarse_stride) {
                insertPos(&positions, &count, max_for_chunk, abs_pos, end_pos, c);
            }
        } else {
            // Non-last chunk (e.g., 0..8192): place coarse checkpoints + near-end stride-256/512
            // (chunk end itself is also saved by `encodeSavePrefixCheckpoint`).
            const near_offsets = [_]usize{ 256, 512, 1024 };
            for (near_offsets) |off| {
                if (end_pos > off) {
                    const aligned = ((end_pos - off) / 256) * 256;
                    insertPos(&positions, &count, max_for_chunk, abs_pos, end_pos, aligned);
                }
            }
            const coarse_stride: usize = if (chunk_len <= 4096) 1024 else 2048;
            var c = ((abs_pos / coarse_stride) + 1) * coarse_stride;
            while (c < end_pos and count < max_for_chunk) : (c += coarse_stride) {
                insertPos(&positions, &count, max_for_chunk, abs_pos, end_pos, c);
            }
        }

        // Sort ascending for deterministic slot ordering
        std.mem.sort(usize, positions[0..count], {}, std.sort.asc(usize));
        for (0..count) |i| {
            out_tok_counts[i] = @intCast(positions[i] - abs_pos);
        }
        return count;
    }

    /// Extends `planInPassCheckpoints` with exact multimodal image-block boundary checkpoints
    /// (`run_end`, `run_end + 1`, `run_end + 3` for each image token run inside `chunk`), enabling
    /// near-100% LM prefix-cache hits when a follow-up request asks a different question about the
    /// same cached image even on prompts shorter than 1024 tokens.
    fn planInPassCheckpointsWithImages(
        abs_pos: usize,
        chunk: []const u32,
        total_len: usize,
        is_last: bool,
        image_token_id: u32,
        has_images: bool,
        out_tok_counts: *[MAX_PREFIX_CHECKPOINTS]u32,
    ) usize {
        var count = planInPassCheckpoints(abs_pos, chunk.len, total_len, is_last, out_tok_counts);
        if (!has_images or chunk.len < 4) return count;

        const insertLocal = struct {
            fn call(arr: *[MAX_PREFIX_CHECKPOINTS]u32, cnt: *usize, chunk_len: usize, local_tc: usize) void {
                if (local_tc < 3 or local_tc >= chunk_len) return;
                const tc_u32: u32 = @intCast(local_tc);
                for (arr[0..cnt.*]) |existing| {
                    if (existing == tc_u32) return;
                }
                if (cnt.* < MAX_PREFIX_CHECKPOINTS) {
                    arr[cnt.*] = tc_u32;
                    cnt.* += 1;
                }
            }
        }.call;

        var i: usize = 0;
        while (i < chunk.len) {
            if (chunk[i] != image_token_id) {
                i += 1;
                continue;
            }
            while (i < chunk.len and chunk[i] == image_token_id) : (i += 1) {}
            // Exact end of image tokens, after `<|end_message|>`, and after `<|message_user|><|content_text|>`
            insertLocal(out_tok_counts, &count, chunk.len, i);
            insertLocal(out_tok_counts, &count, chunk.len, i + 1);
            insertLocal(out_tok_counts, &count, chunk.len, i + 3);
        }

        if (count > 1) {
            std.mem.sort(u32, out_tok_counts[0..count], {}, std.sort.asc(u32));
        }
        return count;
    }

    /// Computes chunk size during prefill:
    /// - When `has_inpass_ckpts` is true (Wave 10): NEVER tail-splits — always runs full `@min(chunk_cap, rem)`
    ///   chunks (`2024`, `4071`, `7636` in 1 chunk; `8773`, `9921` in 2 chunks!), writing stride-128/256
    ///   ShortConv checkpoints in-pass inside `encodeForwardChunk` (`-81 to -86 ms` prefill speedup!).
    /// - Fallback (`has_inpass_ckpts == false`): splits near prompt end so prefix caching remains active.
    fn nextPrefillChunkLenForMode(
        rem: usize,
        chunk_cap: usize,
        total_len: usize,
        allow_prefix_cache: bool,
        has_inpass_ckpts: bool,
    ) usize {
        if (!allow_prefix_cache or total_len < 1024 or has_inpass_ckpts) return @min(chunk_cap, rem);
        if (rem >= chunk_cap) return chunk_cap;
        if (rem == 4096 or rem == 2048) return rem;
        if (rem > 512) {
            const body = ((rem - 129) / 128) * 128;
            if (body >= 256) return body;
            return 256;
        }
        if (rem > 256) {
            const body = ((rem - 1) / 128) * 128;
            if (body >= 256) return body;
            return 256;
        }
        if (rem > 128) return 128;
        return rem;
    }

    fn nextPrefillChunkLen(rem: usize, chunk_cap: usize, total_len: usize, allow_prefix_cache: bool) usize {
        return nextPrefillChunkLenForMode(rem, chunk_cap, total_len, allow_prefix_cache, false);
    }

    /// Finds the deepest valid hybrid KV+ShortConv checkpoint owned by `slot` matching `prompt_tokens`.
    fn findBestPrefixCheckpointForSlot(
        self: *const Inkling2Session,
        slot: usize,
        prompt_tokens: []const u32,
        need_dspark: bool,
        has_images: bool,
        image_hash: u64,
    ) ?PrefixCheckpoint {
        if (slot >= self.batch_slots_cap or self.prefix_sconv_pool == null) return null;
        const cached = self.slotCachedSlice(slot);
        if (cached.len == 0 or prompt_tokens.len == 0) return null;
        if (has_images) {
            if (!self.slotCachedHadImages(slot) or image_hash == 0 or image_hash != self.slotCachedImageHash(slot)) return null;
        } else {
            if (self.slotCachedHadImages(slot)) return null;
        }

        const max_cmp = @min(cached.len, prompt_tokens.len);
        var lcp: usize = 0;
        while (lcp < max_cmp and cached[lcp] == prompt_tokens[lcp]) : (lcp += 1) {}
        if (lcp == 0) return null;

        const limit = if (need_dspark) @min(lcp, self.slotCachedDsparkLen(slot)) else lcp;
        if (limit == 0) return null;

        const owner: u8 = @intCast(slot);
        const live_max = @max(self.slotMaxWrittenPos(slot), if (self.batch_slots[slot].in_use) self.batch_slots[slot].pos else 0);
        var best: ?PrefixCheckpoint = null;
        for (self.prefix_ckpts) |c| {
            if (!c.valid or c.owner_slot != owner or c.pos == 0 or c.pos > limit) continue;
            // Exact-match 0-rem hit requires saved `final_h` (+ `dspark.newest_buf` if DSpark-only active on slot 0).
            if (c.pos == prompt_tokens.len) {
                if (!c.has_final_h or self.prefix_final_h_pool == null) continue;
                if (slot == 0 and need_dspark and self.dflash2 == null and (!c.has_dspark_newest or self.prefix_dspark_newest_pool == null)) continue;
            }
            // Verify sliding-window KV ring buffer has not overwritten `[c.pos - window .. c.pos - 1]`
            if (live_max > self.sliding_cap and live_max > c.pos and (live_max - c.pos) > self.sliding_slack) {
                continue;
            }
            if (best == null or c.pos > best.?.pos) {
                best = c;
            }
        }
        return best;
    }

    /// Finds the deepest valid hybrid KV+ShortConv checkpoint across ALL allocated batch slots,
    /// breaking exact-length ties in favor of `preferred_slot` (in-place zero-copy hit).
    fn findBestPrefixCheckpointAcrossSlots(
        self: *const Inkling2Session,
        prompt_tokens: []const u32,
        need_dspark: bool,
        has_images: bool,
        image_hash: u64,
        preferred_slot: ?usize,
    ) ?PrefixCheckpoint {
        var best: ?PrefixCheckpoint = null;
        for (0..self.batch_slots_cap) |s| {
            if (self.findBestPrefixCheckpointForSlot(s, prompt_tokens, need_dspark, has_images, image_hash)) |cand| {
                if (best == null or cand.pos > best.?.pos or
                    (cand.pos == best.?.pos and preferred_slot != null and s == preferred_slot.?))
                {
                    best = cand;
                }
            }
        }
        return best;
    }

    /// Finds the deepest valid hybrid KV+ShortConv checkpoint matching a prefix of `prompt_tokens` on slot 0.
    fn findBestPrefixCheckpoint(
        self: *const Inkling2Session,
        prompt_tokens: []const u32,
        need_dspark: bool,
        has_images: bool,
        image_hash: u64,
    ) ?PrefixCheckpoint {
        return self.findBestPrefixCheckpointForSlot(0, prompt_tokens, need_dspark, has_images, image_hash);
    }

    inline fn wBuf(self: *const Inkling2Session, ref: TensorRef) *const Buffer {
        return self.weights.bufFor(ref);
    }

    fn chooseSplitK(kv_len: usize) u32 {
        if (kv_len < 128) return 1;
        if (kv_len < 512) return 4;
        if (kv_len < 2048) return 8;
        if (kv_len < 8192) return 16;
        return 32;
    }

    /// Encodes a chunk of `m` tokens (`1 <= m <= scratch_chunk_cap`) for `slot_idx` into an
    /// already-open concurrent Metal 4 compute encoder `enc`.
    fn encodeEmbedLookupRmsNorm(
        self: *const Inkling2Session,
        enc: *metal.ComputeEncoder,
        tok_ids_byte_off: u64,
        out_off: u64,
        m: usize,
        use_preloaded: bool,
        use_bf16_graph: bool,
    ) void {
        const cfg = self.cfg;
        const emb_p = kernels_mod.EmbedParams{
            .m = @intCast(m),
            .hidden = @intCast(cfg.hidden_size),
            .use_preloaded = if (use_preloaded) 1 else 0,
            .image_token_id = cfg.image_token_id,
            .eps = cfg.rms_norm_eps,
        };
        if (self.weights.embed_is_a8g64) {
            const emb_pipe = if (use_bf16_graph)
                &self.kernels.embed_lookup_rms_norm_bf16out_a8g64.?
            else
                &self.kernels.embed_lookup_rms_norm_a8g64;
            enc.dispatchThreadgroupsFast(
                emb_pipe,
                .{ m, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &self.tok_ids_buf, .offset = tok_ids_byte_off, .index = 0 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 1 },
                    .{ .buffer = &self.preloaded_emb_buf, .index = 2 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_norm_off, .index = 3 },
                    .{ .buffer = &self.scratch_buf, .offset = out_off, .index = 4 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_scales_off, .index = 5 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_biases_off, .index = 6 },
                },
                &.{BytesBinding.fromValue(kernels_mod.EmbedParams, &emb_p, 7)},
            );
        } else {
            const emb_pipe = if (use_bf16_graph)
                &self.kernels.embed_lookup_rms_norm_bf16out.?
            else
                &self.kernels.embed_lookup_rms_norm;
            enc.dispatchThreadgroupsFast(
                emb_pipe,
                .{ m, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = &self.tok_ids_buf, .offset = tok_ids_byte_off, .index = 0 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_off, .index = 1 },
                    .{ .buffer = &self.preloaded_emb_buf, .index = 2 },
                    .{ .buffer = &self.weights.trunk_buf, .offset = self.weights.embed_norm_off, .index = 3 },
                    .{ .buffer = &self.scratch_buf, .offset = out_off, .index = 4 },
                },
                &.{BytesBinding.fromValue(kernels_mod.EmbedParams, &emb_p, 5)},
            );
        }
    }

    fn encodeForwardChunk(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        tok_ids_byte_off: u64,
        pos_buf_byte_off: u64,
        use_preloaded: bool,
        m: usize,
        start_pos: usize,
        logits_count: usize,
        unembed_mode: UnembedMode,
        save_conv_snapshots: bool,
        capture_taps: bool,
        slot_idx: usize,
        use_rollback_buf: bool,
        inpass_ckpts: ?*const InPassCkptPlan,
    ) !void {
        const cfg = self.cfg;
        const H = cfg.hidden_size;
        const Q = cfg.qDim();
        const KV = cfg.kvDim();
        const R = cfg.relDim();
        const use_bf16_graph = self.canUseBf16GraphForward(m);
        const block_stride_elems: usize = if (!use_bf16_graph and self.scratch.bf16_arena)
            (self.scratch_chunk_cap / 2) * H
        else
            self.scratch_chunk_cap * H;
        const block_stride_bytes: u64 = block_stride_elems * @as(u64, if (use_bf16_graph) 2 else 4);
        const tap_stride_bytes: u64 = self.scratch_chunk_cap * H * 4;
        const S = self.scratch;
        const sb = &self.scratch_buf;
        const kv_base: u64 = @as(u64, slot_idx) * self.kv_slot_bytes;
        const sc_base: u64 = @as(u64, slot_idx) * self.sconv_slot_bytes;
        const snap_live = (slot_idx < self.sconv_snap_slots_cap);
        const snap_base: u64 = if (snap_live) @as(u64, slot_idx) * self.sconv_snap_slot_bytes else 0;
        const rb_buf_off: u64 = @as(u64, slot_idx) * 8;
        const has_inpass_ckpts = (inpass_ckpts != null and inpass_ckpts.?.num_ckpts > 0 and self.prefix_sconv_pool != null);
        var ckpt_kv_p: kernels_mod.SconvCkptParams = undefined;
        var ckpt_h_p: kernels_mod.SconvCkptParams = undefined;
        if (has_inpass_ckpts) {
            const plan = inpass_ckpts.?;
            ckpt_kv_p = .{
                .slot_stride_elems = self.sconv_slot_bytes / 4,
                .channels = @intCast(KV),
                .num_ckpts = @intCast(plan.num_ckpts),
                .ckpt_tok_counts = plan.tok_counts,
                .ckpt_slots = plan.slots,
            };
            ckpt_h_p = .{
                .slot_stride_elems = self.sconv_slot_bytes / 4,
                .channels = @intCast(H),
                .num_ckpts = @intCast(plan.num_ckpts),
                .ckpt_tok_counts = plan.tok_counts,
                .ckpt_slots = plan.slots,
            };
        }

        if (slot_idx == 0) {
            if (self.sconv_needs_zero) {
                enc.fillBuffer(&self.sconv_buf, 0, self.sconv_slot_bytes, 0);
                enc.blitBarrier();
                self.sconv_needs_zero = false;
                self.setSlotConvRollback(0, -1);
            }
        } else if (self.batch_slots[slot_idx].sconv_needs_zero) {
            enc.fillBuffer(&self.sconv_buf, sc_base, self.sconv_slot_bytes, 0);
            enc.blitBarrier();
            self.batch_slots[slot_idx].sconv_needs_zero = false;
            self.setSlotConvRollback(slot_idx, -1);
        }
        const conv_rollback_idx: i32 = if (slot_idx < self.sconv_snap_slots_cap) self.getSlotConvRollback(slot_idx) else -1;
        if (slot_idx < self.sconv_snap_slots_cap) self.setSlotConvRollback(slot_idx, -1);

        const want_taps = capture_taps and (cfg.has_dspark or self.dflash2 != null) and self.taps_buf != null;
        const tap_ids: []const usize = if (self.dflash2) |*df|
            df.cfg.target_layer_ids[0..df.cfg.tap_count]
        else
            cfg.dspark.target_layer_ids[0..cfg.dspark.tap_count];

        var x_cur: u64 = S.x_a;

        // 1. Embedding lookup + embed_norm (Wave 9 BF16-out when end-to-end BF16 graph is active)
        self.encodeEmbedLookupRmsNorm(enc, tok_ids_byte_off, x_cur, m, use_preloaded, use_bf16_graph);
        enc.memoryBarrier();

        var num_blocks: usize = 0;
        var prelude_num_blocks: usize = 0;
        var num_bank: usize = 0;
        const total_visits = cfg.totalVisits();
        const mh_bytes: u64 = m * H * 4;
        const mh_bf16_bytes: u64 = m * H * 2;
        const mh_act_bytes: u64 = if (use_bf16_graph) mh_bf16_bytes else mh_bytes;
        const use_multi_bar = (H % 4 == 0 and H <= 4096);
        const use_hm_attn = (cfg.head_dim == 128 and cfg.d_rel <= 16);
        const use_bf16_attn_act = use_bf16_graph or self.canUseBf16AttnAct(m);

        for (0..total_visits) |visit| {
            const vinfo = cfg.visitInfo(visit);
            const li = vinfo.layer_idx;
            const L = &self.weights.layers[li];
            const vc = &self.visits[visit];

            // Tap capture & prelude save (read-only on x_cur; concurrent with Stage B)
            if (want_taps) {
                for (tap_ids, 0..) |tid, t_slot| {
                    if (tid == visit) {
                        if (use_bf16_graph) {
                            self.kernels.encodeCopyBf16ToF32(enc, sb, x_cur, &self.taps_buf.?, t_slot * tap_stride_bytes, @intCast(m * H));
                        } else {
                            try self.kernels.encodeCopyF32(enc, sb, x_cur, &self.taps_buf.?, t_slot * tap_stride_bytes, @intCast(m * H));
                        }
                    }
                }
            }
            if (cfg.num_passes > 1 and visit == cfg.core_start) {
                if (use_bf16_graph) {
                    self.kernels.encodeCopyBf16(enc, sb, x_cur, sb, S.prelude_x, @intCast(m * H));
                } else {
                    try self.kernels.encodeCopyF32(enc, sb, x_cur, sb, S.prelude_x, @intCast(m * H));
                }
                prelude_num_blocks = num_blocks;
            }

            // Loop restart: build message bank + ping-pong restore prelude concurrently
            if (vinfo.is_loop_restart) {
                num_bank = 0;
                const skip_start = prelude_num_blocks + 1;
                if (skip_start < num_blocks) {
                    for (skip_start..num_blocks) |bi| {
                        if (use_bf16_graph) {
                            self.kernels.encodeCopyBf16(enc, sb, S.blocks + bi * block_stride_bytes, sb, S.bank + num_bank * block_stride_bytes, @intCast(m * H));
                        } else {
                            try self.kernels.encodeCopyF32(enc, sb, S.blocks + bi * block_stride_bytes, sb, S.bank + num_bank * block_stride_bytes, @intCast(m * H));
                        }
                        num_bank += 1;
                    }
                }
                if (use_bf16_graph) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, null, 0, sb, S.bank + num_bank * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                } else {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.bank + num_bank * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                }
                num_bank += 1;

                const x_next: u64 = if (x_cur == S.x_a) S.x_b else S.x_a;
                if (use_bf16_graph) {
                    self.kernels.encodeCopyBf16(enc, sb, S.prelude_x, sb, x_next, @intCast(m * H));
                } else {
                    try self.kernels.encodeCopyF32(enc, sb, S.prelude_x, sb, x_next, @intCast(m * H));
                }
                x_cur = x_next;
                num_blocks = prelude_num_blocks;
                enc.memoryBarrier();
            }

            // ---- Stage B/C/D: Cross-Pass Messages + Pre-Attention BlockAttnResidual (+ Fused RMSNorm!) ----
            const use_messages = (L.is_loop and vinfo.pass_idx > 0 and num_bank > 0);
            if (use_messages) {
                const msg_bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_bank),
                    .has_partial = 0,
                    .num_queries = 4,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(
                        enc,
                        sb,
                        S.bank,
                        null,
                        0,
                        self.wBuf(self.weights.message_queries),
                        self.weights.message_queries.off + L.loop_idx * 4 * H * 4,
                        null,
                        0,
                        sb,
                        S.msg,
                        msg_bar_p,
                    );
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(
                        enc,
                        sb,
                        S.bank,
                        null,
                        0,
                        self.wBuf(self.weights.message_queries),
                        self.weights.message_queries.off + L.loop_idx * 4 * H * 4,
                        null,
                        0,
                        sb,
                        S.msg,
                        msg_bar_p,
                    );
                }
            }

            var q_src_off: u64 = S.q_norm;
            var k_src_off: u64 = S.q_norm;
            var v_src_off: u64 = S.q_norm;

            if (!L.has_attn_query) {
                if (use_bf16_graph) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                } else if (use_bf16_attn_act) {
                    self.kernels.encodeRmsNormToBf16(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                } else {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
            } else if (!use_messages and use_multi_bar) {
                // FUSED BlockAttnResidual + RMSNorm in 1 single kernel (Wave 9 BF16-IO / Wave 8 BF16-out)
                if (L.is_global) {
                    const bar_p = kernels_mod.BlockAttnResMultiParams{
                        .m = @intCast(m),
                        .dim = @intCast(H),
                        .block_stride_elems = @intCast(block_stride_elems),
                        .num_blocks = @intCast(num_blocks),
                        .has_partial = 1,
                        .num_queries = 3,
                        .fuse_rms_norm = 1,
                        .norm_w_stride_elems = @intCast(H),
                        .eps = cfg.rms_norm_eps,
                    };
                    if (use_bf16_graph) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Io(
                            enc,
                            sb,
                            S.blocks,
                            sb,
                            x_cur,
                            self.wBuf(L.attn_query),
                            L.attn_query.off,
                            self.wBuf(L.qkv_norm_packed),
                            L.qkv_norm_packed.off,
                            sb,
                            S.res_qkv,
                            bar_p,
                        );
                        q_src_off = S.res_qkv + 0 * mh_bf16_bytes;
                        k_src_off = S.res_qkv + 1 * mh_bf16_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bf16_bytes;
                    } else if (use_bf16_attn_act) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Out(
                            enc,
                            sb,
                            S.blocks,
                            sb,
                            x_cur,
                            self.wBuf(L.attn_query),
                            L.attn_query.off,
                            self.wBuf(L.qkv_norm_packed),
                            L.qkv_norm_packed.off,
                            sb,
                            S.res_qkv,
                            bar_p,
                        );
                        q_src_off = S.res_qkv + 0 * mh_bf16_bytes;
                        k_src_off = S.res_qkv + 1 * mh_bf16_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bf16_bytes;
                    } else {
                        self.kernels.encodeBlockAttnResidualMulti(
                            enc,
                            sb,
                            S.blocks,
                            sb,
                            x_cur,
                            self.wBuf(L.attn_query),
                            L.attn_query.off,
                            self.wBuf(L.qkv_norm_packed),
                            L.qkv_norm_packed.off,
                            sb,
                            S.res_qkv,
                            bar_p,
                        );
                        q_src_off = S.res_qkv + 0 * mh_bytes;
                        k_src_off = S.res_qkv + 1 * mh_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bytes;
                    }
                } else {
                    const bar_p = kernels_mod.BlockAttnResMultiParams{
                        .m = @intCast(m),
                        .dim = @intCast(H),
                        .block_stride_elems = @intCast(block_stride_elems),
                        .num_blocks = @intCast(num_blocks),
                        .has_partial = 1,
                        .num_queries = 1,
                        .fuse_rms_norm = 1,
                        .norm_w_stride_elems = 0,
                        .eps = cfg.rms_norm_eps,
                    };
                    if (use_bf16_graph) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Io(
                            enc,
                            sb,
                            S.blocks,
                            sb,
                            x_cur,
                            self.wBuf(L.attn_query),
                            L.attn_query.off,
                            self.wBuf(L.q_norm),
                            L.q_norm.off,
                            sb,
                            S.q_norm,
                            bar_p,
                        );
                    } else if (use_bf16_attn_act) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Out(
                            enc,
                            sb,
                            S.blocks,
                            sb,
                            x_cur,
                            self.wBuf(L.attn_query),
                            L.attn_query.off,
                            self.wBuf(L.q_norm),
                            L.q_norm.off,
                            sb,
                            S.q_norm,
                            bar_p,
                        );
                    } else {
                        self.kernels.encodeBlockAttnResidualMulti(
                            enc,
                            sb,
                            S.blocks,
                            sb,
                            x_cur,
                            self.wBuf(L.attn_query),
                            L.attn_query.off,
                            self.wBuf(L.q_norm),
                            L.q_norm.off,
                            sb,
                            S.q_norm,
                            bar_p,
                        );
                    }
                }
                enc.memoryBarrier();
            } else {
                // Message-gated pass (or non-multiple-of-4 dim fallback)
                const n_q: u32 = if (L.is_global) 3 else 1;
                const bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = n_q,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(
                        enc,
                        sb,
                        S.blocks,
                        sb,
                        x_cur,
                        self.wBuf(L.attn_query),
                        L.attn_query.off,
                        null,
                        0,
                        sb,
                        S.res_qkv,
                        bar_p,
                    );
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(
                        enc,
                        sb,
                        S.blocks,
                        sb,
                        x_cur,
                        self.wBuf(L.attn_query),
                        L.attn_query.off,
                        null,
                        0,
                        sb,
                        S.res_qkv,
                        bar_p,
                    );
                }
                enc.memoryBarrier();

                const k_res_off = if (L.is_global) S.res_qkv + 1 * mh_act_bytes else S.res_qkv;
                const v_res_off = if (L.is_global) S.res_qkv + 2 * mh_act_bytes else S.res_qkv;
                if (use_bf16_graph) {
                    self.encodeMessageGateTripleBf16WithNorm(
                        enc,
                        S.res_qkv,
                        k_res_off,
                        v_res_off,
                        S.msg + 0 * mh_bf16_bytes,
                        S.msg + 1 * mh_bf16_bytes,
                        S.msg + 2 * mh_bf16_bytes,
                        L.controllers[0],
                        L.controllers[1],
                        L.controllers[2],
                        L.q_norm,
                        L.k_norm,
                        L.v_norm,
                        S.q_in,
                        S.k_in,
                        S.v_in,
                        S.q_norm,
                        S.k_norm,
                        S.v_norm,
                        m,
                    );
                } else {
                    try self.encodeMessageGateTriple(
                        enc,
                        S.res_qkv,
                        k_res_off,
                        v_res_off,
                        S.msg + 0 * mh_bytes,
                        S.msg + 1 * mh_bytes,
                        S.msg + 2 * mh_bytes,
                        L.controllers[0],
                        L.controllers[1],
                        L.controllers[2],
                        S.q_in,
                        S.k_in,
                        S.v_in,
                        m,
                    );
                    if (use_bf16_attn_act) {
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.q_in, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.k_in, self.wBuf(L.k_norm), L.k_norm.off, sb, S.k_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.v_in, self.wBuf(L.v_norm), L.v_norm.off, sb, S.v_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    } else {
                        try self.kernels.encodeRmsNorm(enc, sb, S.q_in, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        try self.kernels.encodeRmsNorm(enc, sb, S.k_in, self.wBuf(L.k_norm), L.k_norm.off, sb, S.k_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        try self.kernels.encodeRmsNorm(enc, sb, S.v_in, self.wBuf(L.v_norm), L.v_norm.off, sb, S.v_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();
                }
                q_src_off = S.q_norm;
                k_src_off = S.k_norm;
                v_src_off = S.v_norm;
            }

            // ---- Stage E: Attention Projections (HINT8-PC/B256 or Wave 9 BF16-IO / Wave 8 BF16-in) ----
            const mh_bf16: u64 = alignUp(m * H * 2, 64);
            const use_bf16_qkv = (!use_bf16_attn_act and m >= 256 and
                self.kernels.f32_to_bf16_pad != null and
                self.kernels.bf16_gemm_128x128_bf16_in != null and
                (3 * mh_bf16 <= self.scratch_chunk_cap * 2 * H * 4));
            if (self.weights.hint8 != null) {
                try self.encodeAttnProjsHint8(
                    enc,
                    L,
                    vinfo.layer_idx,
                    q_src_off,
                    k_src_off,
                    v_src_off,
                    m,
                    use_bf16_graph or use_bf16_attn_act,
                    use_bf16_graph,
                );
            } else if (use_bf16_graph) {
                self.kernels.encodeLinearFused4Bf16Io(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    self.kernels.encodeLinearFused4Bf16Io(
                        enc,
                        sb,
                        k_src_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_sconv_proj),
                        L.k_sconv_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.k_dyn_w,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                    self.kernels.encodeLinearFused4Bf16Io(
                        enc,
                        sb,
                        v_src_off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_sconv_proj),
                        L.v_sconv_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        sb,
                        S.v,
                        sb,
                        S.v_dyn_w,
                        sb,
                        S.v,
                        sb,
                        S.v,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                } else if (k_src_off == v_src_off) {
                    self.kernels.encodeLinearFused4Bf16Io(
                        enc,
                        sb,
                        k_src_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.v,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(KV),
                        0,
                        0,
                    );
                } else {
                    self.kernels.encodeLinearBf16Io(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                    self.kernels.encodeLinearBf16Io(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                }
            } else if (use_bf16_attn_act) {
                self.kernels.encodeLinearFused4Bf16In(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    self.kernels.encodeLinearFused4Bf16In(
                        enc,
                        sb,
                        k_src_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_sconv_proj),
                        L.k_sconv_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.k_dyn_w,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                    self.kernels.encodeLinearFused4Bf16In(
                        enc,
                        sb,
                        v_src_off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_sconv_proj),
                        L.v_sconv_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        sb,
                        S.v,
                        sb,
                        S.v_dyn_w,
                        sb,
                        S.v,
                        sb,
                        S.v,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                } else if (k_src_off == v_src_off) {
                    self.kernels.encodeLinearFused4Bf16In(
                        enc,
                        sb,
                        k_src_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.v,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(KV),
                        0,
                        0,
                    );
                } else {
                    self.kernels.encodeLinearBf16In(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                    self.kernels.encodeLinearBf16In(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                }
            } else if (m == 1 or (m <= 32 and (self.kernels.bf16_gemm_fused4_f32 != null or self.kernels.bf16_gemv_fused4_multi_f32 != null))) {
                // Fuse (q, r, gate, sink) sharing q_src_off into 1 zero-copy dispatch!
                self.kernels.encodeLinearFused4(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    // Fuse (k_proj, k_sconv_proj) and (v_proj, v_sconv_proj) concurrently!
                    self.kernels.encodeLinearFused4(
                        enc,
                        sb,
                        k_src_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_sconv_proj),
                        L.k_sconv_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.k_dyn_w,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                    self.kernels.encodeLinearFused4(
                        enc,
                        sb,
                        v_src_off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_sconv_proj),
                        L.v_sconv_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        sb,
                        S.v,
                        sb,
                        S.v_dyn_w,
                        sb,
                        S.v,
                        sb,
                        S.v,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                } else if (k_src_off == v_src_off) {
                    // Sliding non-message layer: fuse (k_proj, v_proj) sharing q_src_off!
                    self.kernels.encodeLinearFused4(
                        enc,
                        sb,
                        k_src_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.v,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(KV),
                        0,
                        0,
                    );
                } else {
                    try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                    try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                }
            } else if (use_bf16_qkv) {
                // Wave 6/7 BF16-input 128x128 NAX prefill (aliases dead gate_pair_0 -> 0 extra VRAM!)
                const q_bf16_off: u64 = S.gate_pair_0;
                const k_bf16_off: u64 = if (k_src_off == q_src_off) q_bf16_off else q_bf16_off + mh_bf16;
                const v_bf16_off: u64 = if (v_src_off == q_src_off) q_bf16_off else if (v_src_off == k_src_off) k_bf16_off else q_bf16_off + 2 * mh_bf16;
                self.kernels.encodeF32ToBf16Pad(enc, sb, q_src_off, sb, q_bf16_off, @intCast(m), @intCast(m), @intCast(H));
                if (k_bf16_off != q_bf16_off) {
                    self.kernels.encodeF32ToBf16Pad(enc, sb, k_src_off, sb, k_bf16_off, @intCast(m), @intCast(m), @intCast(H));
                }
                if (v_bf16_off != q_bf16_off and v_bf16_off != k_bf16_off) {
                    self.kernels.encodeF32ToBf16Pad(enc, sb, v_src_off, sb, v_bf16_off, @intCast(m), @intCast(m), @intCast(H));
                }
                enc.memoryBarrier();

                if (self.kernels.bf16_gemm_fused4_128x128_bf16_in != null and Q >= 1024) {
                    self.kernels.encodeLinearFused4Bf16In128x128(
                        enc,
                        sb,
                        q_bf16_off,
                        self.wBuf(L.q_proj),
                        L.q_proj.off,
                        self.wBuf(L.r_proj),
                        L.r_proj.off,
                        self.wBuf(L.gate_proj),
                        L.gate_proj.off,
                        self.wBuf(L.sink_proj),
                        L.sink_proj.off,
                        sb,
                        S.q,
                        sb,
                        S.r,
                        sb,
                        S.gate,
                        sb,
                        S.sink,
                        @intCast(m),
                        @intCast(H),
                        @intCast(Q),
                        @intCast(R),
                        @intCast(Q),
                        @intCast(cfg.num_attention_heads),
                    );
                } else {
                    if (Q >= 1024) {
                        self.kernels.encodeLinearBf16In128x128(enc, sb, q_bf16_off, self.wBuf(L.q_proj), L.q_proj.off, null, 0, null, 0, sb, S.q, @intCast(m), @intCast(Q), @intCast(H), 0.0);
                        self.kernels.encodeLinearBf16In128x128(enc, sb, q_bf16_off, self.wBuf(L.gate_proj), L.gate_proj.off, null, 0, null, 0, sb, S.gate, @intCast(m), @intCast(Q), @intCast(H), 0.0);
                    } else {
                        try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.q_proj), L.q_proj.off, null, 0, null, 0, sb, S.q, @intCast(m), @intCast(Q), @intCast(H), 0.0);
                        try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.gate_proj), L.gate_proj.off, null, 0, null, 0, sb, S.gate, @intCast(m), @intCast(Q), @intCast(H), 0.0);
                    }
                    try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.r_proj), L.r_proj.off, null, 0, null, 0, sb, S.r, @intCast(m), @intCast(R), @intCast(H), 0.0);
                    try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.sink_proj), L.sink_proj.off, null, 0, null, 0, sb, S.sink, @intCast(m), @intCast(cfg.num_attention_heads), @intCast(H), 0.0);
                }
                if (self.kernels.bf16_gemm_fused4_128x128_bf16_in != null and !L.is_global and k_bf16_off == v_bf16_off and KV >= 1024) {
                    self.kernels.encodeLinearFused4Bf16In128x128(
                        enc,
                        sb,
                        k_bf16_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.v,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(KV),
                        0,
                        0,
                    );
                } else if (self.kernels.bf16_gemm_fused4_128x128_bf16_in != null and L.is_global and KV >= 1024) {
                    self.kernels.encodeLinearFused4Bf16In128x128(
                        enc,
                        sb,
                        k_bf16_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_sconv_proj),
                        L.k_sconv_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.k_dyn_w,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                    self.kernels.encodeLinearFused4Bf16In128x128(
                        enc,
                        sb,
                        v_bf16_off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_sconv_proj),
                        L.v_sconv_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        sb,
                        S.v,
                        sb,
                        S.v_dyn_w,
                        sb,
                        S.v,
                        sb,
                        S.v,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                } else {
                    if (KV >= 1024) {
                        self.kernels.encodeLinearBf16In128x128(enc, sb, k_bf16_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                        self.kernels.encodeLinearBf16In128x128(enc, sb, v_bf16_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                    } else {
                        try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                        try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                    }
                    if (L.is_global) {
                        try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, null, 0, null, 0, sb, S.k_dyn_w, @intCast(m), @intCast(cfg.num_key_value_heads * 4), @intCast(H), 0.0);
                        try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, null, 0, null, 0, sb, S.v_dyn_w, @intCast(m), @intCast(cfg.num_key_value_heads * 4), @intCast(H), 0.0);
                    }
                }
            } else {
                // m > 1: batched BF16 GEMM / Multi-GEMV (all 6-8 concurrent!)
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.q_proj), L.q_proj.off, null, 0, null, 0, sb, S.q, @intCast(m), @intCast(Q), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.r_proj), L.r_proj.off, null, 0, null, 0, sb, S.r, @intCast(m), @intCast(R), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.gate_proj), L.gate_proj.off, null, 0, null, 0, sb, S.gate, @intCast(m), @intCast(Q), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.sink_proj), L.sink_proj.off, null, 0, null, 0, sb, S.sink, @intCast(m), @intCast(cfg.num_attention_heads), @intCast(H), 0.0);
                if (L.is_global) {
                    try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, null, 0, null, 0, sb, S.k_dyn_w, @intCast(m), @intCast(cfg.num_key_value_heads * 4), @intCast(H), 0.0);
                    try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, null, 0, null, 0, sb, S.v_dyn_w, @intCast(m), @intCast(cfg.num_key_value_heads * 4), @intCast(H), 0.0);
                }
            }
            enc.memoryBarrier();

            // ---- Stage F: Fused K/V ShortConv + Head-Major KV Append || prepare_qr_heads_posbuf (CONCURRENT!) ----
            const kv_sc_p = kernels_mod.KvShortConvPrepParams{
                .m = @intCast(m),
                .num_kv_heads = @intCast(cfg.num_key_value_heads),
                .head_dim = @intCast(cfg.head_dim),
                .is_dynamic = if (L.is_global) 1 else 0,
                .save_per_token = if (save_conv_snapshots) 1 else 0,
                .restore_snap_idx = conv_rollback_idx,
                .cache_cap = @intCast(vc.cap),
                .cache_mask = vc.mask,
                .qk_thresh = cfg.qk_l2_clip_threshold,
                .eps = cfg.rms_norm_eps,
            };
            const kv_sc_bufs = [_]metal.BufferBinding{
                .{ .buffer = sb, .offset = S.k, .index = 0 },
                .{ .buffer = sb, .offset = S.v, .index = 1 },
                .{ .buffer = &self.sconv_buf, .offset = sc_base + vc.k_sconv_off, .index = 2 },
                .{ .buffer = &self.sconv_buf, .offset = sc_base + vc.v_sconv_off, .index = 3 },
                .{ .buffer = self.wBuf(L.k_sconv_w), .offset = L.k_sconv_w.off, .index = 4 },
                .{ .buffer = self.wBuf(L.v_sconv_w), .offset = L.v_sconv_w.off, .index = 5 },
                .{ .buffer = sb, .offset = S.k_dyn_w, .index = 6 },
                .{ .buffer = sb, .offset = S.v_dyn_w, .index = 7 },
                .{ .buffer = &self.sconv_snap_buf, .offset = if (snap_live) snap_base + vc.k_sconv_snap_off else 0, .index = 8 },
                .{ .buffer = &self.sconv_snap_buf, .offset = if (snap_live) snap_base + vc.v_sconv_snap_off else 0, .index = 9 },
                .{ .buffer = &self.kv_cache_buf, .offset = kv_base + vc.k_cache_off, .index = 10 },
                .{ .buffer = &self.kv_cache_buf, .offset = kv_base + vc.v_cache_off, .index = 11 },
                .{ .buffer = &self.pos_buf, .offset = pos_buf_byte_off, .index = 12 },
            };
            const kv_sc_bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.KvShortConvPrepParams, &kv_sc_p, 13)};
            if (use_bf16_graph) {
                if (use_rollback_buf) {
                    const kv_sc_rb_bufs = [_]metal.BufferBinding{
                        kv_sc_bufs[0],
                        kv_sc_bufs[1],
                        kv_sc_bufs[2],
                        kv_sc_bufs[3],
                        kv_sc_bufs[4],
                        kv_sc_bufs[5],
                        kv_sc_bufs[6],
                        kv_sc_bufs[7],
                        kv_sc_bufs[8],
                        kv_sc_bufs[9],
                        kv_sc_bufs[10],
                        kv_sc_bufs[11],
                        kv_sc_bufs[12],
                        .{ .buffer = &self.rollback_buf, .offset = rb_buf_off, .index = 13 },
                    };
                    const kv_sc_rb_bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.KvShortConvPrepParams, &kv_sc_p, 14)};
                    if (m >= 4) {
                        enc.dispatchThreadgroupsFast(
                            &self.kernels.kv_short_conv_prep_append_verify_bf16in_rb.?,
                            .{ cfg.num_key_value_heads, m - 2, 1 },
                            .{ 128, 1, 1 },
                            &kv_sc_rb_bufs,
                            &kv_sc_rb_bytes,
                        );
                    } else {
                        enc.dispatchThreadgroupsFast(
                            &self.kernels.kv_short_conv_prep_append_bf16in_rb.?,
                            .{ cfg.num_key_value_heads, 1, 1 },
                            .{ 128, 1, 1 },
                            &kv_sc_rb_bufs,
                            &kv_sc_rb_bytes,
                        );
                    }
                } else if (m >= 32 and !save_conv_snapshots and conv_rollback_idx < 0) {
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.kv_short_conv_prep_append_prefill_bf16in.?,
                        .{ cfg.num_key_value_heads, (m + 31) / 32, 1 },
                        .{ 128, 1, 1 },
                        &kv_sc_bufs,
                        &kv_sc_bytes,
                    );
                } else if (m >= 4 and conv_rollback_idx < 3 and self.kernels.kv_short_conv_prep_append_verify_bf16in != null) {
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.kv_short_conv_prep_append_verify_bf16in.?,
                        .{ cfg.num_key_value_heads, m - 2, 1 },
                        .{ 128, 1, 1 },
                        &kv_sc_bufs,
                        &kv_sc_bytes,
                    );
                } else {
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.kv_short_conv_prep_append_bf16in.?,
                        .{ cfg.num_key_value_heads, 1, 1 },
                        .{ 128, 1, 1 },
                        &kv_sc_bufs,
                        &kv_sc_bytes,
                    );
                }
            } else if (m >= 32 and !save_conv_snapshots and conv_rollback_idx < 0 and self.kernels.kv_short_conv_prep_append_prefill != null) {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.kv_short_conv_prep_append_prefill.?,
                    .{ cfg.num_key_value_heads, (m + 31) / 32, 1 },
                    .{ 128, 1, 1 },
                    &kv_sc_bufs,
                    &kv_sc_bytes,
                );
            } else if (m >= 4 and conv_rollback_idx < 3 and self.kernels.kv_short_conv_prep_append_verify != null) {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.kv_short_conv_prep_append_verify.?,
                    .{ cfg.num_key_value_heads, m - 2, 1 },
                    .{ 128, 1, 1 },
                    &kv_sc_bufs,
                    &kv_sc_bytes,
                );
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.kv_short_conv_prep_append,
                    .{ cfg.num_key_value_heads, 1, 1 },
                    .{ 128, 1, 1 },
                    &kv_sc_bufs,
                    &kv_sc_bytes,
                );
            }
            // In-pass K/V ShortConv prefix checkpoints (all tok_counts >= 3 -> read-only on S.k/S.v, 100% concurrent!)
            if (has_inpass_ckpts) {
                const pool = &self.prefix_sconv_pool.?;
                self.kernels.encodeSconvSaveCkpts(enc, use_bf16_graph, sb, S.k, &self.sconv_buf, sc_base + vc.k_sconv_off, pool, vc.k_sconv_off, ckpt_kv_p);
                self.kernels.encodeSconvSaveCkpts(enc, use_bf16_graph, sb, S.v, &self.sconv_buf, sc_base + vc.v_sconv_off, pool, vc.v_sconv_off, ckpt_kv_p);
            }

            const qr_p = kernels_mod.PrepQrParams{
                .m = @intCast(m),
                .num_heads = @intCast(cfg.num_attention_heads),
                .head_dim = @intCast(cfg.head_dim),
                .d_rel = @intCast(cfg.d_rel),
                .start_pos = @intCast(start_pos),
                .is_global = if (L.is_global) 1 else 0,
                .n_floor = @intCast(cfg.log_scaling_n_floor),
                .log_alpha = cfg.log_scaling_alpha,
                .qk_thresh = cfg.qk_l2_clip_threshold,
                .rel_thresh = cfg.rel_l2_clip_threshold,
            };
            const qr_pipe = if (use_bf16_graph)
                &self.kernels.prepare_qr_heads_posbuf_bf16_io.?
            else
                &self.kernels.prepare_qr_heads_posbuf;
            enc.dispatchThreadgroupsFast(
                qr_pipe,
                .{ cfg.num_attention_heads, m, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = self.wBuf(L.q_scale), .offset = L.q_scale.off, .index = 1 },
                    .{ .buffer = sb, .offset = S.r, .index = 2 },
                    .{ .buffer = self.wBuf(L.rel_scale), .offset = L.rel_scale.off, .index = 3 },
                    .{ .buffer = &self.pos_buf, .offset = pos_buf_byte_off, .index = 4 },
                },
                &.{BytesBinding.fromValue(kernels_mod.PrepQrParams, &qr_p, 5)},
            );
            enc.memoryBarrier();

            // ---- Stage H: Head-Major GQA SDPA (Wave 9 BC=128 Global + BC=64 Sliding BF16-IO FlashAttention & Verify!) ----
            const rel_extent = if (L.is_global) cfg.rel_extent else cfg.sliding_window_size;
            const use_verify_sdpa = (use_hm_attn and m >= 4 and m <= 16 and
                (if (use_bf16_graph) self.kernels.inkling2_sdpa_verify_gqa_splitk_bf16_io != null else self.kernels.inkling2_sdpa_verify_gqa_splitk != null));
            const use_gqa_flash_f32in = (!use_bf16_graph and use_hm_attn and !use_verify_sdpa and m >= 16 and L.is_global and
                self.kernels.inkling2_sdpa_prefill_flash_gqa_bf16out != null and
                self.kernels.hasBf16LinearForM(@intCast(m), @intCast(H)));
            const use_bf16_sdpa_out = use_bf16_graph or use_gqa_flash_f32in or (use_hm_attn and !use_verify_sdpa and m >= 16 and
                self.kernels.inkling2_sdpa_prefill_flash_bf16out != null and
                self.kernels.hasBf16LinearForM(@intCast(m), @intCast(H)));
            if (use_hm_attn and !use_verify_sdpa and m >= 16) {
                const sdpa_p = kernels_mod.Inkling2SdpaHmParams{
                    .m = @intCast(m),
                    .num_heads = @intCast(cfg.num_attention_heads),
                    .num_kv_heads = @intCast(cfg.num_key_value_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .d_rel = @intCast(cfg.d_rel),
                    .rel_extent = @intCast(rel_extent),
                    .window_size = @intCast(cfg.sliding_window_size),
                    .is_global = if (L.is_global) 1 else 0,
                    .cache_cap = @intCast(vc.cap),
                    .cache_mask = vc.mask,
                    .num_splits = 1,
                    .rel_transposed = 1,
                };
                const flash_bufs = [_]metal.BufferBinding{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = sb, .offset = S.r, .index = 1 },
                    .{ .buffer = sb, .offset = S.gate, .index = 2 },
                    .{ .buffer = sb, .offset = S.sink, .index = 3 },
                    .{ .buffer = &self.kv_cache_buf, .offset = kv_base + vc.k_cache_off, .index = 4 },
                    .{ .buffer = &self.kv_cache_buf, .offset = kv_base + vc.v_cache_off, .index = 5 },
                    .{ .buffer = self.wBuf(L.rel_proj_t), .offset = L.rel_proj_t.off, .index = 6 },
                    .{ .buffer = &self.pos_buf, .offset = pos_buf_byte_off, .index = 7 },
                    .{ .buffer = sb, .offset = S.attn_out, .index = 8 },
                };
                const flash_bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.Inkling2SdpaHmParams, &sdpa_p, 9)};
                const flash_pipe = if (use_bf16_graph)
                    (if (L.is_global) &self.kernels.inkling2_sdpa_prefill_flash_gqa_bf16_io.? else &self.kernels.inkling2_sdpa_prefill_flash_bf16_io.?)
                else if (use_gqa_flash_f32in)
                    &self.kernels.inkling2_sdpa_prefill_flash_gqa_bf16out.?
                else if (use_bf16_sdpa_out)
                    &self.kernels.inkling2_sdpa_prefill_flash_bf16out.?
                else
                    &self.kernels.inkling2_sdpa_prefill_flash;
                enc.dispatchThreadgroupsFast(
                    flash_pipe,
                    .{ cfg.num_attention_heads, (m + 31) / 32, 1 },
                    .{ 128, 1, 1 },
                    &flash_bufs,
                    &flash_bytes,
                );
            } else {
                const eff_kv_len = if (L.is_global) (start_pos + m) else @min(start_pos + m, cfg.sliding_window_size);
                const num_splits: u32 = chooseSplitK(eff_kv_len);
                const sdpa_p = kernels_mod.Inkling2SdpaHmParams{
                    .m = @intCast(m),
                    .num_heads = @intCast(cfg.num_attention_heads),
                    .num_kv_heads = @intCast(cfg.num_key_value_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .d_rel = @intCast(cfg.d_rel),
                    .rel_extent = @intCast(rel_extent),
                    .window_size = @intCast(cfg.sliding_window_size),
                    .is_global = if (L.is_global) 1 else 0,
                    .cache_cap = @intCast(vc.cap),
                    .cache_mask = vc.mask,
                    .num_splits = num_splits,
                    .rel_transposed = 1,
                };
                const splitk_bufs = [_]metal.BufferBinding{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = sb, .offset = S.r, .index = 1 },
                    .{ .buffer = sb, .offset = S.gate, .index = 2 },
                    .{ .buffer = sb, .offset = S.sink, .index = 3 },
                    .{ .buffer = &self.kv_cache_buf, .offset = kv_base + vc.k_cache_off, .index = 4 },
                    .{ .buffer = &self.kv_cache_buf, .offset = kv_base + vc.v_cache_off, .index = 5 },
                    .{ .buffer = self.wBuf(L.rel_proj_t), .offset = L.rel_proj_t.off, .index = 6 },
                    .{ .buffer = &self.pos_buf, .offset = pos_buf_byte_off, .index = 7 },
                    .{ .buffer = sb, .offset = S.sdpa_partial_ml, .index = 8 },
                    .{ .buffer = sb, .offset = S.sdpa_partial_acc, .index = 9 },
                    .{ .buffer = sb, .offset = S.attn_out, .index = 10 },
                };
                const splitk_bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.Inkling2SdpaHmParams, &sdpa_p, 11)};
                if (use_verify_sdpa) {
                    const verify_pipe = if (use_bf16_graph)
                        &self.kernels.inkling2_sdpa_verify_gqa_splitk_bf16_io.?
                    else
                        &self.kernels.inkling2_sdpa_verify_gqa_splitk.?;
                    enc.dispatchThreadgroupsFast(
                        verify_pipe,
                        .{ cfg.num_key_value_heads, num_splits, (m + 7) / 8 },
                        .{ 128, 1, 1 },
                        &splitk_bufs,
                        &splitk_bytes,
                    );
                } else {
                    const dec_pipe = if (use_bf16_graph)
                        &self.kernels.inkling2_sdpa_decode_gqa_splitk_bf16_io.?
                    else
                        &self.kernels.inkling2_sdpa_decode_gqa_splitk;
                    enc.dispatchThreadgroupsFast(
                        dec_pipe,
                        .{ cfg.num_key_value_heads, num_splits, m },
                        .{ 128, 1, 1 },
                        &splitk_bufs,
                        &splitk_bytes,
                    );
                }
                if (num_splits > 1) {
                    enc.memoryBarrier();
                    const comb_pipe = if (use_bf16_graph)
                        &self.kernels.inkling2_sdpa_splitk_combine_bf16_io.?
                    else
                        &self.kernels.inkling2_sdpa_splitk_combine;
                    enc.dispatchThreadgroupsFast(
                        comb_pipe,
                        .{ cfg.num_attention_heads, m, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.sdpa_partial_ml, .index = 0 },
                            .{ .buffer = sb, .offset = S.sdpa_partial_acc, .index = 1 },
                            .{ .buffer = sb, .offset = S.gate, .index = 2 },
                            .{ .buffer = sb, .offset = S.attn_out, .index = 3 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.Inkling2SdpaHmParams, &sdpa_p, 4)},
                    );
                }
            }
            enc.memoryBarrier();

            // ---- Stage I: o_proj (+ concurrent boundary block push when L.is_boundary!) ----
            if (self.weights.hint8 != null) {
                try self.encodeOProjHint8(
                    enc,
                    L,
                    vinfo.layer_idx,
                    m,
                    use_bf16_graph or use_bf16_sdpa_out,
                    use_bf16_graph,
                    x_cur,
                    &num_blocks,
                    block_stride_bytes,
                );
            } else if (use_bf16_graph) {
                self.kernels.encodeLinearBf16Io(enc, sb, S.attn_out, self.wBuf(L.o_proj), L.o_proj.off, null, 0, null, 0, sb, S.o_proj, @intCast(m), @intCast(H), @intCast(Q), 0.0);
                if (L.is_boundary) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    num_blocks += 1;
                }
            } else if (use_bf16_sdpa_out) {
                self.kernels.encodeLinearBf16In(enc, sb, S.attn_out, self.wBuf(L.o_proj), L.o_proj.off, null, 0, null, 0, sb, S.o_proj, @intCast(m), @intCast(H), @intCast(Q), 0.0);
                if (L.is_boundary) {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    num_blocks += 1;
                }
            } else if (m >= 256 and H >= 1024 and Q <= 4 * H and
                self.kernels.f32_to_bf16_pad != null and
                self.kernels.bf16_gemm_128x128_bf16_in != null)
            {
                self.kernels.encodeF32ToBf16Pad(enc, sb, S.attn_out, sb, S.gate_pair_0, @intCast(m), @intCast(m), @intCast(Q));
                if (L.is_boundary) {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    num_blocks += 1;
                }
                enc.memoryBarrier();
                self.kernels.encodeLinearBf16In128x128(enc, sb, S.gate_pair_0, self.wBuf(L.o_proj), L.o_proj.off, null, 0, null, 0, sb, S.o_proj, @intCast(m), @intCast(H), @intCast(Q), 0.0);
            } else {
                try self.kernels.encodeLinear(enc, sb, S.attn_out, self.wBuf(L.o_proj), L.o_proj.off, null, 0, null, 0, sb, S.o_proj, @intCast(m), @intCast(H), @intCast(Q), 0.0);
                if (L.is_boundary) {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    num_blocks += 1;
                }
            }
            enc.memoryBarrier();

            // ---- Stage J: Fused attn_sconv (+ residual add on non-boundary, direct write to S.residual!) ----
            const attn_conv_p = kernels_mod.ShortConvFusedParams{
                .m = @intCast(m),
                .channels = @intCast(H),
                .save_per_token = if (save_conv_snapshots) 1 else 0,
                .add_residual = if (L.is_boundary) 0 else 1,
                .restore_snap_idx = conv_rollback_idx,
            };
            const attn_conv_bufs = [_]metal.BufferBinding{
                .{ .buffer = sb, .offset = S.o_proj, .index = 0 },
                .{ .buffer = &self.sconv_buf, .offset = sc_base + vc.attn_sconv_off, .index = 1 },
                .{ .buffer = self.wBuf(L.attn_sconv_w), .offset = L.attn_sconv_w.off, .index = 2 },
                .{ .buffer = sb, .offset = x_cur, .index = 3 },
                .{ .buffer = sb, .offset = S.residual, .index = 4 },
                .{ .buffer = &self.sconv_snap_buf, .offset = if (snap_live) snap_base + vc.attn_sconv_snap_off else 0, .index = 5 },
            };
            const attn_conv_bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.ShortConvFusedParams, &attn_conv_p, 6)};
            if (use_bf16_graph) {
                if (use_rollback_buf) {
                    const attn_conv_rb_bufs = [_]metal.BufferBinding{
                        attn_conv_bufs[0],
                        attn_conv_bufs[1],
                        attn_conv_bufs[2],
                        attn_conv_bufs[3],
                        attn_conv_bufs[4],
                        attn_conv_bufs[5],
                        .{ .buffer = &self.rollback_buf, .offset = rb_buf_off, .index = 6 },
                    };
                    const attn_conv_rb_bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.ShortConvFusedParams, &attn_conv_p, 7)};
                    enc.dispatchThreadsFast(
                        &self.kernels.short_conv_seq_fused_bf16_io_rb.?,
                        .{ H, 1, 1 },
                        .{ @min(@as(u64, 64), H), 1, 1 },
                        &attn_conv_rb_bufs,
                        &attn_conv_rb_bytes,
                    );
                } else if (m >= 32 and !save_conv_snapshots and conv_rollback_idx < 0) {
                    enc.dispatchThreadsFast(
                        &self.kernels.short_conv_seq_prefill_bf16_io.?,
                        .{ H, (m + 31) / 32, 1 },
                        .{ @min(@as(u64, 256), H), 1, 1 },
                        &attn_conv_bufs,
                        &attn_conv_bytes,
                    );
                } else {
                    enc.dispatchThreadsFast(
                        &self.kernels.short_conv_seq_fused_bf16_io.?,
                        .{ H, 1, 1 },
                        .{ @min(@as(u64, 64), H), 1, 1 },
                        &attn_conv_bufs,
                        &attn_conv_bytes,
                    );
                }
            } else if (m >= 32 and !save_conv_snapshots and conv_rollback_idx < 0 and self.kernels.short_conv_seq_prefill != null) {
                enc.dispatchThreadsFast(
                    &self.kernels.short_conv_seq_prefill.?,
                    .{ H, (m + 31) / 32, 1 },
                    .{ @min(@as(u64, 256), H), 1, 1 },
                    &attn_conv_bufs,
                    &attn_conv_bytes,
                );
            } else {
                enc.dispatchThreadsFast(
                    &self.kernels.short_conv_seq_fused,
                    .{ H, 1, 1 },
                    .{ @min(@as(u64, 64), H), 1, 1 },
                    &attn_conv_bufs,
                    &attn_conv_bytes,
                );
            }
            if (has_inpass_ckpts) {
                self.kernels.encodeSconvSaveCkpts(enc, use_bf16_graph, sb, S.o_proj, &self.sconv_buf, sc_base + vc.attn_sconv_off, &self.prefix_sconv_pool.?, vc.attn_sconv_off, ckpt_h_p);
            }
            enc.memoryBarrier();

            // ---- Stage K: Pre-MLP BlockAttentionResidual (+ Fused MLP Norm; Wave 9 BF16-IO / Wave 8 BF16-out) ----
            const use_bf16_mlp_act = use_bf16_graph or self.canUseBf16MlpAct(L, m);
            if (!use_messages and use_multi_bar) {
                const mlp_bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = 1,
                    .fuse_rms_norm = 1,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(
                        enc,
                        sb,
                        S.blocks,
                        sb,
                        S.residual,
                        self.wBuf(L.mlp_query),
                        L.mlp_query.off,
                        self.wBuf(L.mlp_norm),
                        L.mlp_norm.off,
                        sb,
                        S.mlp_norm,
                        mlp_bar_p,
                    );
                } else if (use_bf16_mlp_act) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Out(
                        enc,
                        sb,
                        S.blocks,
                        sb,
                        S.residual,
                        self.wBuf(L.mlp_query),
                        L.mlp_query.off,
                        self.wBuf(L.mlp_norm),
                        L.mlp_norm.off,
                        sb,
                        S.mlp_norm,
                        mlp_bar_p,
                    );
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(
                        enc,
                        sb,
                        S.blocks,
                        sb,
                        S.residual,
                        self.wBuf(L.mlp_query),
                        L.mlp_query.off,
                        self.wBuf(L.mlp_norm),
                        L.mlp_norm.off,
                        sb,
                        S.mlp_norm,
                        mlp_bar_p,
                    );
                }
                enc.memoryBarrier();
            } else {
                const mlp_bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = 1,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(
                        enc,
                        sb,
                        S.blocks,
                        sb,
                        S.residual,
                        self.wBuf(L.mlp_query),
                        L.mlp_query.off,
                        null,
                        0,
                        sb,
                        S.mlp_in,
                        mlp_bar_p,
                    );
                    enc.memoryBarrier();
                    if (use_messages) {
                        self.encodeMessageGateSingleBf16WithNorm(enc, S.mlp_in, S.msg + 3 * mh_bf16_bytes, L.controllers[3], L.mlp_norm, S.mlp_in, S.mlp_norm, m);
                    } else {
                        self.kernels.encodeRmsNormBf16Io(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        enc.memoryBarrier();
                    }
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(
                        enc,
                        sb,
                        S.blocks,
                        sb,
                        S.residual,
                        self.wBuf(L.mlp_query),
                        L.mlp_query.off,
                        null,
                        0,
                        sb,
                        S.mlp_in,
                        mlp_bar_p,
                    );
                    enc.memoryBarrier();
                    if (use_messages) {
                        try self.encodeMessageGateSingle(enc, S.mlp_in, S.msg + 3 * mh_bytes, L.controllers[3], S.mlp_in, m);
                    }
                    if (use_bf16_mlp_act) {
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    } else {
                        try self.kernels.encodeRmsNorm(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();
                }
            }

            // ---- Stage L: Router (Wave 10 fused BF16-in TopK for m<=16 / BF16-in linear + TopK) + MoE ----
            try self.encodeRouter(enc, L, m, use_bf16_mlp_act);

            _ = self.encodeMoeBlock(enc, L, m, use_bf16_mlp_act, use_bf16_graph, false);
            enc.memoryBarrier();

            // ---- Fused mlp_sconv + Residual Add -> x_cur (eliminates vec_add_f32!) ----
            const mlp_conv_p = kernels_mod.ShortConvFusedParams{
                .m = @intCast(m),
                .channels = @intCast(H),
                .save_per_token = if (save_conv_snapshots) 1 else 0,
                .add_residual = 1,
                .restore_snap_idx = conv_rollback_idx,
            };
            const mlp_conv_bufs = [_]metal.BufferBinding{
                .{ .buffer = sb, .offset = S.moe_out, .index = 0 },
                .{ .buffer = &self.sconv_buf, .offset = sc_base + vc.mlp_sconv_off, .index = 1 },
                .{ .buffer = self.wBuf(L.mlp_sconv_w), .offset = L.mlp_sconv_w.off, .index = 2 },
                .{ .buffer = sb, .offset = S.residual, .index = 3 },
                .{ .buffer = sb, .offset = x_cur, .index = 4 },
                .{ .buffer = &self.sconv_snap_buf, .offset = if (snap_live) snap_base + vc.mlp_sconv_snap_off else 0, .index = 5 },
            };
            const mlp_conv_bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.ShortConvFusedParams, &mlp_conv_p, 6)};
            if (use_bf16_graph) {
                if (use_rollback_buf) {
                    const mlp_conv_rb_bufs = [_]metal.BufferBinding{
                        mlp_conv_bufs[0],
                        mlp_conv_bufs[1],
                        mlp_conv_bufs[2],
                        mlp_conv_bufs[3],
                        mlp_conv_bufs[4],
                        mlp_conv_bufs[5],
                        .{ .buffer = &self.rollback_buf, .offset = rb_buf_off, .index = 6 },
                    };
                    const mlp_conv_rb_bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.ShortConvFusedParams, &mlp_conv_p, 7)};
                    enc.dispatchThreadsFast(
                        &self.kernels.short_conv_seq_fused_bf16_io_rb.?,
                        .{ H, 1, 1 },
                        .{ @min(@as(u64, 64), H), 1, 1 },
                        &mlp_conv_rb_bufs,
                        &mlp_conv_rb_bytes,
                    );
                } else if (m >= 32 and !save_conv_snapshots and conv_rollback_idx < 0) {
                    enc.dispatchThreadsFast(
                        &self.kernels.short_conv_seq_prefill_bf16_io.?,
                        .{ H, (m + 31) / 32, 1 },
                        .{ @min(@as(u64, 256), H), 1, 1 },
                        &mlp_conv_bufs,
                        &mlp_conv_bytes,
                    );
                } else {
                    enc.dispatchThreadsFast(
                        &self.kernels.short_conv_seq_fused_bf16_io.?,
                        .{ H, 1, 1 },
                        .{ @min(@as(u64, 64), H), 1, 1 },
                        &mlp_conv_bufs,
                        &mlp_conv_bytes,
                    );
                }
            } else if (m >= 32 and !save_conv_snapshots and conv_rollback_idx < 0 and self.kernels.short_conv_seq_prefill != null) {
                enc.dispatchThreadsFast(
                    &self.kernels.short_conv_seq_prefill.?,
                    .{ H, (m + 31) / 32, 1 },
                    .{ @min(@as(u64, 256), H), 1, 1 },
                    &mlp_conv_bufs,
                    &mlp_conv_bytes,
                );
            } else {
                enc.dispatchThreadsFast(
                    &self.kernels.short_conv_seq_fused,
                    .{ H, 1, 1 },
                    .{ @min(@as(u64, 64), H), 1, 1 },
                    &mlp_conv_bufs,
                    &mlp_conv_bytes,
                );
            }
            if (has_inpass_ckpts) {
                self.kernels.encodeSconvSaveCkpts(enc, use_bf16_graph, sb, S.moe_out, &self.sconv_buf, sc_base + vc.mlp_sconv_off, &self.prefix_sconv_pool.?, vc.mlp_sconv_off, ckpt_h_p);
            }
            enc.memoryBarrier();
        }

        // ---- Final BlockAttentionResidual + Fused Final RMSNorm (always outputs F32 `S.final_h`!) ----
        if (want_taps or (logits_count > 0 and unembed_mode != .none)) {
            const final_bar_p = kernels_mod.BlockAttnResMultiParams{
                .m = @intCast(m),
                .dim = @intCast(H),
                .block_stride_elems = @intCast(block_stride_elems),
                .num_blocks = @intCast(num_blocks),
                .has_partial = 1,
                .num_queries = 1,
                .fuse_rms_norm = 1,
                .norm_w_stride_elems = 0,
                .eps = cfg.rms_norm_eps,
            };
            if (use_bf16_graph) {
                self.kernels.encodeBlockAttnResidualMultiBf16In(
                    enc,
                    sb,
                    S.blocks,
                    sb,
                    x_cur,
                    self.wBuf(self.weights.final_query),
                    self.weights.final_query.off,
                    self.wBuf(self.weights.final_norm),
                    self.weights.final_norm.off,
                    sb,
                    S.final_h,
                    final_bar_p,
                );
            } else {
                self.kernels.encodeBlockAttnResidualMulti(
                    enc,
                    sb,
                    S.blocks,
                    sb,
                    x_cur,
                    self.wBuf(self.weights.final_query),
                    self.weights.final_query.off,
                    self.wBuf(self.weights.final_norm),
                    self.weights.final_norm.off,
                    sb,
                    S.final_h,
                    final_bar_p,
                );
            }
            enc.memoryBarrier();

            // Final tap capture & Unembed are independent (both read F32 final_h)
            if (want_taps) {
                for (tap_ids, 0..) |tid, t_slot| {
                    if (tid == total_visits) {
                        try self.kernels.encodeCopyF32(enc, sb, S.final_h, &self.taps_buf.?, t_slot * tap_stride_bytes, @intCast(m * H));
                    }
                }
            }

            if (logits_count > 0 and unembed_mode != .none) {
                const start_tok = m - logits_count;
                const x_off = S.final_h + start_tok * H * 4;
                if (self.weights.hint8 != null) {
                    self.encodeUnembedHint8(enc, x_off, logits_count, unembed_mode);
                } else switch (unembed_mode) {
                    .none => {},
                    .logits => {
                        try self.kernels.encodeLinear(
                            enc,
                            sb,
                            x_off,
                            &self.weights.trunk_buf,
                            self.weights.unembed_off,
                            null,
                            0,
                            null,
                            0,
                            &self.logits_buf,
                            0,
                            @intCast(logits_count),
                            @intCast(cfg.unpadded_vocab_size),
                            @intCast(H),
                            cfg.final_logit_softcapping,
                        );
                    },
                    .greedy_argmax => {
                        if (logits_count <= 16) {
                            // 2-stage fused NAX unembed+argmax (`m == 1` GEMV, `2 <= m <= 16` native BF16-in NAX):
                            // reads 922 MB unembed ONCE across all verify tokens, skipping 12.8 MB logits store + argmax_rows!
                            self.kernels.encodeUnembedArgmaxWithBf16Scratch(
                                enc,
                                sb,
                                x_off,
                                sb,
                                S.unembed_x_bf16,
                                &self.weights.trunk_buf,
                                self.weights.unembed_off,
                                sb,
                                S.unembed_partial_vals,
                                sb,
                                S.unembed_partial_ids,
                                sb,
                                S.unembed_partial_flags,
                                &self.argmax_ids_buf,
                                0,
                                &self.argmax_vals_buf,
                                0,
                                &self.argmax_flags_buf,
                                0,
                                @intCast(logits_count),
                                @intCast(cfg.unpadded_vocab_size),
                                @intCast(H),
                                0,
                            );
                        } else {
                            // Batched m > 16 (e.g., Suffix K=16..24): read 922 MB unembed ONCE via GEMM (softcap=0),
                            // then reduce all m rows on GPU via argmax_rows_f32 (returns m*4 bytes!).
                            try self.kernels.encodeLinear(
                                enc,
                                sb,
                                x_off,
                                &self.weights.trunk_buf,
                                self.weights.unembed_off,
                                null,
                                0,
                                null,
                                0,
                                &self.logits_buf,
                                0,
                                @intCast(logits_count),
                                @intCast(cfg.unpadded_vocab_size),
                                @intCast(H),
                                0.0,
                            );
                            enc.memoryBarrier();
                            self.kernels.encodeArgmaxRows(
                                enc,
                                &self.logits_buf,
                                0,
                                &self.argmax_ids_buf,
                                0,
                                &self.argmax_vals_buf,
                                0,
                                &self.argmax_flags_buf,
                                0,
                                @intCast(logits_count),
                                @intCast(cfg.unpadded_vocab_size),
                                0,
                            );
                        }
                    },
                    .topk_sumexp => |tk| {
                        try self.kernels.encodeLinear(
                            enc,
                            sb,
                            x_off,
                            &self.weights.trunk_buf,
                            self.weights.unembed_off,
                            null,
                            0,
                            null,
                            0,
                            &self.logits_buf,
                            0,
                            @intCast(logits_count),
                            @intCast(cfg.unpadded_vocab_size),
                            @intCast(H),
                            cfg.final_logit_softcapping,
                        );
                        enc.memoryBarrier();
                        self.kernels.encodeTopkSumexpRows(
                            enc,
                            &self.logits_buf,
                            0,
                            &self.topk_ids_buf,
                            0,
                            &self.topk_vals_buf,
                            0,
                            &self.topk_flags_buf,
                            0,
                            &self.topk_sum_exp_buf,
                            0,
                            @intCast(logits_count),
                            @intCast(cfg.unpadded_vocab_size),
                            tk.top_k,
                            tk.inv_temp,
                        );
                    },
                }
            }
        }
    }

    fn runForwardChunkInternal(
        self: *Inkling2Session,
        tokens: []const u32,
        preloaded_embeds: ?[]const f32,
        logits_count: usize,
        unembed_mode: UnembedMode,
        save_conv_snapshots: bool,
        capture_taps: bool,
        fuse_dspark_ingest: bool,
    ) !void {
        const m = tokens.len;
        if (m == 0 or m > self.max_chunk_cap) return error.InvalidConfig;
        if (self.pos + m > self.max_seq) return error.ContextLengthExceeded;
        if (save_conv_snapshots and m > MAX_VERIFY_TOKENS) return error.InvalidConfig;
        if (logits_count > MAX_VERIFY_TOKENS or logits_count > m) return error.InvalidConfig;
        try self.ensureKvCap(self.pos + m);
        if (save_conv_snapshots) try self.ensureSconvSnapBuf(1);
        if (preloaded_embeds != null) try self.ensurePreloadedEmbCap(m);
        if (self.dspark != null or self.dflash2 != null) {
            var d_need: usize = 0;
            if (fuse_dspark_ingest and capture_taps and self.taps_buf != null) {
                d_need = @max(d_need, self.pos + m);
            }
            for (0..MAX_SPEC_BATCH_SLOTS) |s| {
                const p = self.getSlotPendingDspark(s);
                if (p.m > 0) d_need = @max(d_need, p.start_pos + p.m);
            }
            if (d_need > 0) {
                if (self.dspark) |*d| try d.ensureKvCap(d_need);
                if (self.dflash2) |*df| try df.ensureKvCap(d_need);
            }
        }
        try self.ensureScratchChunkCap(m);

        const H = self.cfg.hidden_size;
        const tok_dst = try self.tok_ids_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..m], tokens);
        const pos_dst = try self.pos_buf.asSliceMut(u32);
        pos_dst[0] = @intCast(self.pos);
        if (preloaded_embeds) |emb| {
            const emb_dst = try self.preloaded_emb_buf.asSliceMut(f32);
            @memcpy(emb_dst[0 .. m * H], emb[0 .. m * H]);
        }

        const start_pos = self.pos;
        self.last_forward_recorded_cold_cb = false;
        const has_dspark_ingest = fuse_dspark_ingest and capture_taps and (self.dspark != null or self.dflash2 != null) and self.taps_buf != null;
        const unembed_tag = std.meta.activeTag(unembed_mode);
        const can_reuse_decode = (m == 1 and preloaded_embeds == null and logits_count == 1 and
            !save_conv_snapshots and !self.sconv_needs_zero and self.pending_conv_rollback < 0 and
            !has_dspark_ingest and (unembed_tag == .greedy_argmax or unembed_tag == .logits));

        if (can_reuse_decode) {
            var async_flush = try self.flushPendingDsparkAsync();
            defer if (async_flush) |*fc| {
                _ = fc.wait(null, "dspark_ingest_flush") catch {};
                fc.deinit();
            };
            const key = DecodeCbKey{
                .sliding_splits = chooseSplitK(@min(start_pos + 1, self.cfg.sliding_window_size)),
                .global_splits = chooseSplitK(start_pos + 1),
                .unembed_tag = unembed_tag,
                .capture_taps = capture_taps,
            };
            const hit = if (self.cached_decode_key) |k|
                (k.sliding_splits == key.sliding_splits and k.global_splits == key.global_splits and
                    k.unembed_tag == key.unembed_tag and k.capture_taps == key.capture_taps and
                    self.cached_decode_cb != null)
            else
                false;

            self.last_forward_recorded_cold_cb = !hit;
            if (!hit) {
                if (self.cached_decode_cb) |*old| old.deinit();
                self.cached_decode_cb = null;
                self.cached_decode_key = null;

                var rcb = try self.device.beginReusableCommandBuffer();
                errdefer rcb.deinit();
                var enc = try rcb.beginComputeEncoderConcurrent();
                try self.encodeForwardChunk(
                    &enc,
                    0,
                    0,
                    false,
                    1,
                    start_pos,
                    1,
                    unembed_mode,
                    false,
                    capture_taps,
                    0,
                    false,
                    null,
                );
                enc.end();
                self.cached_decode_cb = rcb;
                self.cached_decode_key = key;
            }
            _ = try self.cached_decode_cb.?.replayAndWait(null, "inkling2_decode_replay");
            self.pos += 1;
            if (self.pos > self.max_written_pos) self.max_written_pos = self.pos;
            return;
        }

        const can_reuse_verify = (m >= 2 and m <= 16 and preloaded_embeds == null and logits_count == m and
            save_conv_snapshots and !self.sconv_needs_zero and
            !has_dspark_ingest and
            (unembed_tag == .greedy_argmax or unembed_tag == .logits or unembed_tag == .topk_sumexp));

        if (can_reuse_verify) {
            var async_flush = try self.flushPendingDsparkAsync();
            defer if (async_flush) |*fc| {
                _ = fc.wait(null, "dspark_ingest_flush") catch {};
                fc.deinit();
            };
            try self.runReusableVerifyCb(m, start_pos, unembed_mode, capture_taps, 0);
            self.pos += m;
            if (self.pos > self.max_written_pos) self.max_written_pos = self.pos;
            return;
        }

        if (save_conv_snapshots) {
            self.last_snap_base[0] = 0;
            self.sconv_snap_parity[0] = 1;
        }
        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoderConcurrent();
        if (try self.encodeFlushPendingDsparkIngest(&enc)) {
            enc.memoryBarrier();
        }
        try self.encodeForwardChunk(
            &enc,
            0,
            0,
            preloaded_embeds != null,
            m,
            start_pos,
            logits_count,
            unembed_mode,
            save_conv_snapshots,
            capture_taps,
            0,
            false,
            null,
        );
        if (has_dspark_ingest) {
            enc.memoryBarrier();
            var did_df = false;
            if (self.dflash2) |*df| {
                if (df.ctx_len == start_pos) {
                    try df.encodeIngestTaps(&enc, &self.taps_buf.?, self.scratch_chunk_cap, m, start_pos);
                    df.ctx_len = start_pos + m;
                    did_df = true;
                }
            }
            if (self.dspark) |*d| {
                if (d.ctx_len == start_pos) {
                    if (did_df) enc.memoryBarrier();
                    try d.encodeIngestTaps(&enc, &self.taps_buf.?, self.scratch_chunk_cap, m, start_pos);
                    d.ctx_len = start_pos + m;
                }
            }
        }
        enc.end();
        _ = try cmd.commitAndWait(null, "inkling2_forward");
        self.pos += m;
        if (self.pos > self.max_written_pos) self.max_written_pos = self.pos;
    }

    fn runReusableVerifyCb(
        self: *Inkling2Session,
        m: usize,
        start_pos: usize,
        unembed_mode: UnembedMode,
        capture_taps: bool,
        slot_idx: usize,
    ) !void {
        const use_rb_buf = self.canUseRollbackBuf(m) and slot_idx < MAX_SPEC_BATCH_SLOTS;
        const rb: i32 = if (slot_idx < self.sconv_snap_slots_cap) self.getSlotConvRollback(slot_idx) else -1;
        if (use_rb_buf) {
            const rb_dst = try self.rollback_buf.asSliceMut(i32);
            const save_base: i32 = @as(i32, self.sconv_snap_parity[slot_idx]) * 16;
            rb_dst[slot_idx * 2 + 0] = rb;
            rb_dst[slot_idx * 2 + 1] = save_base;
            self.last_snap_base[slot_idx] = save_base;
            self.sconv_snap_parity[slot_idx] ^= 1;
            if (slot_idx < self.sconv_snap_slots_cap) self.setSlotConvRollback(slot_idx, -1);
        } else if (slot_idx < MAX_SPEC_BATCH_SLOTS) {
            self.last_snap_base[slot_idx] = 0;
        }
        const tk_k: u16 = switch (unembed_mode) {
            .topk_sumexp => |tk| @intCast(tk.top_k),
            else => 0,
        };
        const tk_inv_t: u32 = switch (unembed_mode) {
            .topk_sumexp => |tk| @bitCast(tk.inv_temp),
            else => 0,
        };
        const key = VerifyCbKey{
            .m = @intCast(m),
            .sliding_splits = chooseSplitK(@min(start_pos + m, self.cfg.sliding_window_size)),
            .global_splits = chooseSplitK(start_pos + m),
            .conv_rollback_idx = if (use_rb_buf) -2 else rb,
            .unembed_tag = std.meta.activeTag(unembed_mode),
            .capture_taps = capture_taps,
            .slot_idx = @intCast(slot_idx),
            .topk_k = tk_k,
            .inv_temp_bits = tk_inv_t,
        };
        self.verify_cb_tick += 1;
        const tick = self.verify_cb_tick;

        var hit_idx: ?usize = null;
        var victim_idx: usize = 0;
        var oldest_use: u64 = std.math.maxInt(u64);
        for (self.cached_verify_cbs, 0..) |e, i| {
            if (e.key) |k| {
                if (k.eql(key) and e.cb != null) {
                    hit_idx = i;
                    break;
                }
                if (e.last_use < oldest_use) {
                    oldest_use = e.last_use;
                    victim_idx = i;
                }
            } else if (oldest_use != 0) {
                oldest_use = 0;
                victim_idx = i;
            }
        }

        if (hit_idx) |hi| {
            self.last_forward_recorded_cold_cb = false;
            if (!use_rb_buf and slot_idx < self.sconv_snap_slots_cap) self.setSlotConvRollback(slot_idx, -1);
            self.cached_verify_cbs[hi].last_use = tick;
            _ = try self.cached_verify_cbs[hi].cb.?.replayAndWait(null, "inkling2_verify_replay");
            return;
        }

        self.last_forward_recorded_cold_cb = true;
        if (self.cached_verify_cbs[victim_idx].cb) |*old| old.deinit();
        self.cached_verify_cbs[victim_idx] = .{};

        var rcb = try self.device.beginReusableCommandBuffer();
        errdefer rcb.deinit();
        var enc = try rcb.beginComputeEncoderConcurrent();
        try self.encodeForwardChunk(
            &enc,
            0,
            0,
            false,
            m,
            start_pos,
            m,
            unembed_mode,
            true,
            capture_taps,
            slot_idx,
            use_rb_buf,
            null,
        );
        enc.end();
        self.cached_verify_cbs[victim_idx] = .{
            .key = key,
            .cb = rcb,
            .last_use = tick,
        };
        _ = try self.cached_verify_cbs[victim_idx].cb.?.replayAndWait(null, "inkling2_verify_replay");
    }

    /// Dispatches HINT8-PC / HINT8-B256 attention projections (`qrg_bank`, `kv_bank`, plus BF16 `k/v_sconv_proj`).
    fn encodeAttnProjsHint8(
        self: *const Inkling2Session,
        enc: *metal.ComputeEncoder,
        L: *const weights_mod.LayerOffsets,
        layer_idx: usize,
        q_src_off: u64,
        k_src_off: u64,
        v_src_off: u64,
        m: usize,
        act_is_bf16: bool,
        out_is_bf16: bool,
    ) !void {
        const cfg = self.cfg;
        const H: u32 = @intCast(cfg.hidden_size);
        const m32: u32 = @intCast(m);
        const sb = &self.scratch_buf;
        const S = &self.scratch;
        const h8 = &self.weights.hint8.?;
        const hk = &self.kernels.hint8.?;
        const hl = &h8.layers[layer_idx];
        const is_pc = h8.isPerChannel();

        const k_same_as_q = (k_src_off == q_src_off);
        const v_same_as_q = (v_src_off == q_src_off);
        const v_same_as_k = (v_src_off == k_src_off);
        const qrg_view = h8.bankView(hl.qrg_bank, &self.weights.trunk_buf, self.weights.shard_bufs);
        const kv_view = h8.bankView(hl.kv_bank, &self.weights.trunk_buf, self.weights.shard_bufs);

        const q_act_off = S.hint8_act_0;
        const q_s_off = S.hint8_act_scales;
        const k_act_off = if (k_same_as_q) S.hint8_act_0 else S.hint8_act_1;
        const k_s_off = if (k_same_as_q) S.hint8_act_scales else (S.hint8_act_scales + S.hint8_scale_stride);
        const v_act_off = if (v_same_as_q) S.hint8_act_0 else (if (v_same_as_k) k_act_off else S.hint8_act_2);
        const v_s_off = if (v_same_as_q) S.hint8_act_scales else (if (v_same_as_k) k_s_off else (S.hint8_act_scales + 2 * S.hint8_scale_stride));

        // 1. Concurrent activation prep (1x on sliding non-message, 3x concurrent on global/message)
        //    plus concurrent tiny BF16 `k_sconv_proj` / `v_sconv_proj` on global layers!
        hk.encodePrepActAuto(enc, sb, q_src_off, act_is_bf16, sb, q_act_off, sb, q_s_off, m32, H, is_pc, h8.seed);
        if (!k_same_as_q) {
            hk.encodePrepActAuto(enc, sb, k_src_off, act_is_bf16, sb, k_act_off, sb, k_s_off, m32, H, is_pc, h8.seed);
        }
        if (!v_same_as_q and !v_same_as_k) {
            hk.encodePrepActAuto(enc, sb, v_src_off, act_is_bf16, sb, v_act_off, sb, v_s_off, m32, H, is_pc, h8.seed);
        }
        if (L.is_global) {
            const dyn_n: u32 = @intCast(cfg.num_key_value_heads * 4);
            if (out_is_bf16) {
                self.kernels.encodeLinearBf16Io(enc, sb, k_src_off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, null, 0, null, 0, sb, S.k_dyn_w, m32, dyn_n, H, 0.0);
                self.kernels.encodeLinearBf16Io(enc, sb, v_src_off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, null, 0, null, 0, sb, S.v_dyn_w, m32, dyn_n, H, 0.0);
            } else if (act_is_bf16) {
                self.kernels.encodeLinearBf16In(enc, sb, k_src_off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, null, 0, null, 0, sb, S.k_dyn_w, m32, dyn_n, H, 0.0);
                self.kernels.encodeLinearBf16In(enc, sb, v_src_off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, null, 0, null, 0, sb, S.v_dyn_w, m32, dyn_n, H, 0.0);
            } else {
                try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, null, 0, null, 0, sb, S.k_dyn_w, m32, dyn_n, H, 0.0);
                try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, null, 0, null, 0, sb, S.v_dyn_w, m32, dyn_n, H, 0.0);
            }
        }
        enc.memoryBarrier();

        // 2. Concurrent stacked `qrg_bank` + `kv_bank` (or standalone `k`, `v` slices)
        hk.encodeHint8Stacked(
            enc,
            sb,
            q_act_off,
            sb,
            q_s_off,
            qrg_view,
            .{
                .{ .buf = sb, .offset = S.q },
                .{ .buf = sb, .offset = S.r },
                .{ .buf = sb, .offset = S.gate },
                .{ .buf = sb, .offset = S.sink },
            },
            out_is_bf16,
            m32,
            true,
            false,
        );

        if (v_same_as_k) {
            hk.encodeHint8Stacked(
                enc,
                sb,
                k_act_off,
                sb,
                k_s_off,
                kv_view,
                .{
                    .{ .buf = sb, .offset = S.k },
                    .{ .buf = sb, .offset = S.v },
                    .{ .buf = sb, .offset = S.k },
                    .{ .buf = sb, .offset = S.k },
                },
                out_is_bf16,
                m32,
                true,
                false,
            );
        } else {
            hk.encodeHint8Linear(enc, sb, k_act_off, sb, k_s_off, kv_view.sliceView(0), sb, S.k, out_is_bf16, m32, true, 0.0);
            hk.encodeHint8Linear(enc, sb, v_act_off, sb, v_s_off, kv_view.sliceView(1), sb, S.v, out_is_bf16, m32, true, 0.0);
        }
    }

    /// Dispatches HINT8-PC / HINT8-B256 `o_proj` (+ concurrent boundary block push when `L.is_boundary`).
    fn encodeOProjHint8(
        self: *const Inkling2Session,
        enc: *metal.ComputeEncoder,
        L: *const weights_mod.LayerOffsets,
        layer_idx: usize,
        m: usize,
        act_is_bf16: bool,
        out_is_bf16: bool,
        x_cur: u64,
        num_blocks: *usize,
        block_stride_bytes: u64,
    ) !void {
        const cfg = self.cfg;
        const H: u32 = @intCast(cfg.hidden_size);
        const Q: u32 = @intCast(cfg.qDim());
        const m32: u32 = @intCast(m);
        const sb = &self.scratch_buf;
        const S = &self.scratch;
        const h8 = &self.weights.hint8.?;
        const hk = &self.kernels.hint8.?;
        const hl = &h8.layers[layer_idx];
        const o_view = h8.matrixView(hl.o_proj, &self.weights.trunk_buf, self.weights.shard_bufs);

        // Rotate `S.attn_out` concurrently with boundary block RMSNorm!
        hk.encodePrepActAuto(enc, sb, S.attn_out, act_is_bf16, sb, S.hint8_act_0, sb, S.hint8_act_scales, m32, Q, h8.isPerChannel(), h8.seed);
        if (L.is_boundary) {
            if (out_is_bf16) {
                self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks.* * block_stride_bytes, m32, H, cfg.rms_norm_eps);
            } else {
                try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks.* * block_stride_bytes, m32, H, cfg.rms_norm_eps);
            }
            num_blocks.* += 1;
        }
        enc.memoryBarrier();

        hk.encodeHint8Linear(enc, sb, S.hint8_act_0, sb, S.hint8_act_scales, o_view, sb, S.o_proj, out_is_bf16, m32, true, 0.0);
    }

    /// Dispatches HINT8-PC / HINT8-B256 `unembed` (argmax / logits / topk_sumexp with softcap epilogue).
    fn encodeUnembedHint8(
        self: *const Inkling2Session,
        enc: *metal.ComputeEncoder,
        x_f32_off: u64,
        logits_count: usize,
        unembed_mode: UnembedMode,
    ) void {
        self.encodeUnembedHint8FromBuf(enc, &self.scratch_buf, x_f32_off, logits_count, unembed_mode);
    }

    fn encodeUnembedHint8FromBuf(
        self: *const Inkling2Session,
        enc: *metal.ComputeEncoder,
        x_buf: *const Buffer,
        x_f32_off: u64,
        logits_count: usize,
        unembed_mode: UnembedMode,
    ) void {
        const cfg = self.cfg;
        const m32: u32 = @intCast(logits_count);
        const sb = &self.scratch_buf;
        const S = &self.scratch;
        const h8 = &self.weights.hint8.?;
        const hk = &self.kernels.hint8.?;
        const u_view = h8.matrixView(h8.unembed, &self.weights.trunk_buf, self.weights.shard_bufs);

        switch (unembed_mode) {
            .none => {},
            .logits => {
                hk.encodeHint8LmHeadLogits(
                    enc,
                    x_buf,
                    x_f32_off,
                    sb,
                    S.hint8_unembed_act,
                    sb,
                    S.hint8_unembed_scales,
                    u_view,
                    &self.logits_buf,
                    0,
                    m32,
                    cfg.final_logit_softcapping,
                );
            },
            .greedy_argmax => {
                if (logits_count <= 16) {
                    hk.encodeHint8LmHeadArgmax(
                        enc,
                        x_buf,
                        x_f32_off,
                        sb,
                        S.hint8_unembed_act,
                        u_view,
                        sb,
                        S.unembed_partial_vals,
                        sb,
                        S.unembed_partial_ids,
                        sb,
                        S.unembed_partial_flags,
                        &self.argmax_ids_buf,
                        0,
                        &self.argmax_vals_buf,
                        0,
                        &self.argmax_flags_buf,
                        0,
                        m32,
                        0,
                        0.0,
                    );
                } else {
                    hk.encodeHint8LmHeadLogits(
                        enc,
                        x_buf,
                        x_f32_off,
                        sb,
                        S.hint8_unembed_act,
                        sb,
                        S.hint8_unembed_scales,
                        u_view,
                        &self.logits_buf,
                        0,
                        m32,
                        0.0,
                    );
                    enc.memoryBarrier();
                    self.kernels.encodeArgmaxRows(
                        enc,
                        &self.logits_buf,
                        0,
                        &self.argmax_ids_buf,
                        0,
                        &self.argmax_vals_buf,
                        0,
                        &self.argmax_flags_buf,
                        0,
                        m32,
                        @intCast(cfg.unpadded_vocab_size),
                        0,
                    );
                }
            },
            .topk_sumexp => |tk| {
                if (comptime @hasDecl(hint8_mod.Hint8KernelLib, "encodeHint8LmHeadTopkSumexp")) {
                    if (hk.encodeHint8LmHeadTopkSumexp(
                        enc,
                        x_buf,
                        x_f32_off,
                        sb,
                        S.hint8_unembed_act,
                        u_view,
                        &self.logits_buf,
                        0,
                        sb,
                        S.unembed_partial_vals,
                        sb,
                        S.unembed_partial_ids,
                        &self.topk_ids_buf,
                        0,
                        &self.topk_vals_buf,
                        0,
                        &self.topk_flags_buf,
                        0,
                        &self.topk_sum_exp_buf,
                        0,
                        m32,
                        tk.top_k,
                        tk.inv_temp,
                        cfg.final_logit_softcapping,
                    )) return;
                }
                hk.encodeHint8LmHeadLogits(
                    enc,
                    x_buf,
                    x_f32_off,
                    sb,
                    S.hint8_unembed_act,
                    sb,
                    S.hint8_unembed_scales,
                    u_view,
                    &self.logits_buf,
                    0,
                    m32,
                    cfg.final_logit_softcapping,
                );
                enc.memoryBarrier();
                self.kernels.encodeTopkSumexpRows(
                    enc,
                    &self.logits_buf,
                    0,
                    &self.topk_ids_buf,
                    0,
                    &self.topk_vals_buf,
                    0,
                    &self.topk_flags_buf,
                    0,
                    &self.topk_sum_exp_buf,
                    0,
                    m32,
                    @intCast(cfg.unpadded_vocab_size),
                    tk.top_k,
                    tk.inv_temp,
                );
            },
        }
    }

    /// Dispatches the MoE router projection + Top-K selection (`m` tokens).
    /// When `use_bf16_mlp_act` is active at `m <= 16`, `encodeLinearBf16In` automatically dispatches
    /// Wave 10's 128-TG `bf16_gemv_smalln_m16_bf16in` (`0.14–0.23 ms` across `m=1..16`, 5.5–6.8x faster!).
    fn encodeRouter(
        self: *const Inkling2Session,
        enc: *metal.ComputeEncoder,
        L: *const weights_mod.LayerOffsets,
        m: usize,
        use_bf16_mlp_act: bool,
    ) !void {
        const cfg = self.cfg;
        const H = cfg.hidden_size;
        const E = cfg.n_routed_experts;
        const K = cfg.num_experts_per_tok;
        const S = self.scratch;
        const sb = &self.scratch_buf;

        if (use_bf16_mlp_act) {
            self.kernels.encodeLinearBf16In(enc, sb, S.mlp_norm, self.wBuf(L.router_w), L.router_w.off, null, 0, null, 0, sb, S.router_logits, @intCast(m), @intCast(E), @intCast(H), 0.0);
        } else {
            try self.kernels.encodeLinear(enc, sb, S.mlp_norm, self.wBuf(L.router_w), L.router_w.off, null, 0, null, 0, sb, S.router_logits, @intCast(m), @intCast(E), @intCast(H), 0.0);
        }
        enc.memoryBarrier();

        const r_p = kernels_mod.RouterParams{
            .m = @intCast(m),
            .num_experts = @intCast(E),
            .top_k = @intCast(K),
            .route_scale = cfg.route_scale,
        };
        enc.dispatchThreadgroupsFast(
            &self.kernels.moe_router_topk,
            .{ m, 1, 1 },
            .{ 32, 1, 1 },
            &.{
                .{ .buffer = sb, .offset = S.router_logits, .index = 0 },
                .{ .buffer = self.wBuf(L.router_bias), .offset = L.router_bias.off, .index = 1 },
                .{ .buffer = sb, .offset = S.expert_ids, .index = 2 },
                .{ .buffer = sb, .offset = S.expert_weights, .index = 3 },
            },
            &.{BytesBinding.fromValue(kernels_mod.RouterParams, &r_p, 4)},
        );
        enc.memoryBarrier();
    }

    /// Runs a chunk of `m` tokens (`1 <= m <= MAX_BATCH_CHUNK`) through all 48 visits, writing full logits.
    pub fn forwardChunk(
        self: *Inkling2Session,
        tokens: []const u32,
        preloaded_embeds: ?[]const f32,
        logits_count: usize,
        save_conv_snapshots: bool,
        capture_taps: bool,
    ) !void {
        try self.runForwardChunkInternal(
            tokens,
            preloaded_embeds,
            logits_count,
            if (logits_count > 0) .logits else .none,
            save_conv_snapshots,
            capture_taps,
            false,
        );
    }

    /// Dispatches the MoE FFN block for `m` tokens (shared by `encodeForwardChunk` and `encodeBatchedDecodeStep`):
    /// - `m >= 64`: Wave 6 double-buffered `64x128x64` DirX NAX (16 KB TG -> 2 TGs/core overlap on Apple10)
    /// - `6 <= m < 64`: Single-dispatch grouped MoE (`moe_group_tokens` + `*_moe_grouped_*`)
    /// - `2 <= m <= 5`: Wave 6 split-bucket grouped MoE (`cnt=1..3` 4-row/TG `*_lo` + `cnt>=4` NAX concurrently!)
    /// - `m == 1` (or BF16 / fallback): ungrouped `*_moe_gate_up_swiglu` + `*_moe_down_combine`
    /// Returns true if the grouped reduction is deferred to the batched MLP ShortConv.
    fn encodeMoeBlock(
        self: *const Inkling2Session,
        enc: *metal.ComputeEncoder,
        L: *const weights_mod.LayerOffsets,
        m: usize,
        mlp_norm_is_bf16: bool,
        bf16_out: bool,
        batched_decode: bool,
    ) bool {
        const cfg = self.cfg;
        const H = cfg.hidden_size;
        const E = cfg.n_routed_experts;
        const K = cfg.num_experts_per_tok;
        const I = cfg.moe_intermediate_size;
        const S = self.scratch;
        const sb = &self.scratch_buf;

        const moe_p = kernels_mod.MoeParams{
            .m = @intCast(m),
            .hidden = @intCast(H),
            .inter = @intCast(I),
            .top_k = @intCast(K),
            .gate_cap = cfg.mlp_gate_softcap,
            .up_cap = cfg.mlp_up_softcap,
        };

        const can_group = ((L.w13.format == .nvfp4 or L.w13.format == .mxfp8) and E <= 256 and (H % 4 == 0));
        const use_v8 = m >= 2 and (m <= 16 or (m < 64 and bf16_out));
        const has_v8_split_nvfp4 = (mlp_norm_is_bf16 and bf16_out and use_v8 and L.w13.format == .nvfp4 and
            self.kernels.moe_group_tokens_v8_split != null and
            self.kernels.nvfp4_moe_grouped_w13_v8_lo_bf16in != null and
            self.kernels.nvfp4_moe_grouped_w13_v8_hi_bf16in != null and
            self.kernels.nvfp4_moe_grouped_w2_v8_lo_bf16out != null and
            self.kernels.nvfp4_moe_grouped_w2_v8_hi_bf16out != null and
            self.kernels.moe_weighted_reduce_bf16_io != null);
        const has_v8_split_mxfp8 = (mlp_norm_is_bf16 and bf16_out and use_v8 and L.w13.format == .mxfp8 and
            self.kernels.moe_group_tokens_v8_split != null and
            self.kernels.mxfp8_moe_grouped_w13_v8_lo_bf16in != null and
            self.kernels.mxfp8_moe_grouped_w13_v8_hi_bf16in != null and
            self.kernels.mxfp8_moe_grouped_w2_v8_lo_bf16out != null and
            self.kernels.mxfp8_moe_grouped_w2_v8_hi_bf16out != null and
            self.kernels.moe_weighted_reduce_bf16_io != null);
        const has_v8_nvfp4 = (use_v8 and L.w13.format == .nvfp4 and
            self.kernels.moe_group_tokens_v8 != null and
            (if (mlp_norm_is_bf16) self.kernels.nvfp4_moe_grouped_w13_v8_bf16in != null else self.kernels.nvfp4_moe_grouped_w13_v8 != null) and
            (if (bf16_out) self.kernels.nvfp4_moe_grouped_w2_v8_bf16out != null else self.kernels.nvfp4_moe_grouped_w2_v8 != null));
        const has_v8_mxfp8 = (use_v8 and L.w13.format == .mxfp8 and
            self.kernels.moe_group_tokens_v8 != null and
            (if (mlp_norm_is_bf16) self.kernels.mxfp8_moe_grouped_w13_v8_bf16in != null else self.kernels.mxfp8_moe_grouped_w13_v8 != null) and
            (if (bf16_out) self.kernels.mxfp8_moe_grouped_w2_v8_bf16out != null else self.kernels.mxfp8_moe_grouped_w2_v8 != null));
        const has_split_nvfp4 = (!mlp_norm_is_bf16 and m <= 5 and L.w13.format == .nvfp4 and
            self.kernels.moe_group_tokens_split != null and
            self.kernels.nvfp4_moe_grouped_w13_lo != null and
            self.kernels.nvfp4_moe_grouped_w2_lo != null);
        const has_split_mxfp8 = (!mlp_norm_is_bf16 and m <= 5 and L.w13.format == .mxfp8 and
            self.kernels.moe_group_tokens_split != null and
            self.kernels.mxfp8_moe_grouped_w13_lo != null and
            self.kernels.mxfp8_moe_grouped_w2_lo != null);
        const use_grouped_moe = can_group and (m >= 4 or (m >= 2 and (has_v8_split_nvfp4 or has_v8_split_mxfp8 or has_v8_nvfp4 or has_v8_mxfp8 or has_split_nvfp4 or has_split_mxfp8)));

        if (use_grouped_moe) {
            var used_bf16_down_out = false;
            const grp_p = kernels_mod.MoeGroupParams{
                .m = @intCast(m),
                .num_experts = @intCast(E),
                .top_k = @intCast(K),
                .w13_n_tiles = @intCast((I + 3) / 4),
                .w2_n_tiles = @intCast((H + 3) / 4),
            };
            const use_dirx_nvfp4 = (m >= 64 and L.w13.format == .nvfp4 and
                self.kernels.moe_group_tokens_prefill != null and
                (if (mlp_norm_is_bf16) self.kernels.moe_gather_bf16_to_half != null else self.kernels.moe_gather_x_half != null) and
                self.kernels.nvfp4_moe_grouped_w13_dirx != null and
                (if (bf16_out) self.kernels.nvfp4_moe_grouped_w2_dirx_bf16out != null else self.kernels.nvfp4_moe_grouped_w2_dirx != null));
            const use_dirx_mxfp8 = (m >= 64 and L.w13.format == .mxfp8 and
                self.kernels.moe_group_tokens_prefill != null and
                (if (mlp_norm_is_bf16) self.kernels.moe_gather_bf16_to_bf16 != null else self.kernels.moe_gather_x_bf16 != null) and
                self.kernels.mxfp8_moe_grouped_w13_dirx != null and
                (if (bf16_out) self.kernels.mxfp8_moe_grouped_w2_dirx_bf16out != null else self.kernels.mxfp8_moe_grouped_w2_dirx != null));

            if (use_dirx_nvfp4 or use_dirx_mxfp8) {
                const use_parallel_group = (m >= 256 and
                    self.kernels.moe_group_prefill_hist != null and
                    self.kernels.moe_group_prefill_scan != null and
                    self.kernels.moe_group_prefill_scatter != null and
                    self.scratch_chunk_cap * K * H * @as(usize, if (self.scratch.bf16_arena) 2 else 4) >= 64 * 256 * 4);
                if (use_parallel_group) {
                    // Wave 10 3-stage multi-TG parallel prefill grouping (aliases dead `S.moe_down_out` 64 KB; 4.2x faster @ 8k!)
                    const total_pairs = m * K;
                    const num_tiles: usize = @max(@as(usize, 1), @min(@as(usize, 64), (total_pairs + 1023) / 1024));
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.moe_group_prefill_hist.?,
                        .{ num_tiles, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 0 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 1 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeGroupParams, &grp_p, 2)},
                    );
                    enc.memoryBarrier();
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.moe_group_prefill_scan.?,
                        .{ 1, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 0 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 1 },
                            .{ .buffer = sb, .offset = S.moe_indirect_w13, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_indirect_w2, .index = 3 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeGroupParams, &grp_p, 4)},
                    );
                    enc.memoryBarrier();
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.moe_group_prefill_scatter.?,
                        .{ num_tiles, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 0 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 1 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 2 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeGroupParams, &grp_p, 3)},
                    );
                    enc.memoryBarrier();
                } else {
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.moe_group_tokens_prefill.?,
                        .{ 1, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 0 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 1 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_indirect_w13, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_indirect_w2, .index = 4 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeGroupParams, &grp_p, 5)},
                    );
                    enc.memoryBarrier();
                }

                if (use_dirx_nvfp4) {
                    const has_red_bf16 = if (bf16_out) self.kernels.moe_weighted_reduce_bf16_io != null else self.kernels.moe_weighted_reduce_bf16 != null;
                    const use_bf16_out = (self.kernels.nvfp4_moe_grouped_w2_dirx_bf16out != null and has_red_bf16);
                    used_bf16_down_out = use_bf16_out;
                    const gather_pipe = if (mlp_norm_is_bf16)
                        &self.kernels.moe_gather_bf16_to_half.?
                    else
                        &self.kernels.moe_gather_x_half.?;
                    enc.dispatchThreadgroupsFast(
                        gather_pipe,
                        .{ m * K, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 1 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 2 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 3)},
                    );
                    enc.memoryBarrier();
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_w13_dirx.?,
                        sb,
                        S.moe_indirect_w13,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w13.outer), .offset = L.w13.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                    enc.memoryBarrier();
                    const w2_pipe = if (use_bf16_out) &self.kernels.nvfp4_moe_grouped_w2_dirx_bf16out.? else &self.kernels.nvfp4_moe_grouped_w2_dirx.?;
                    enc.dispatchThreadgroupsIndirectFast(
                        w2_pipe,
                        sb,
                        S.moe_indirect_w2,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w2.outer), .offset = L.w2.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                } else {
                    const has_red_bf16 = if (bf16_out) self.kernels.moe_weighted_reduce_bf16_io != null else self.kernels.moe_weighted_reduce_bf16 != null;
                    const use_bf16_out = (self.kernels.mxfp8_moe_grouped_w2_dirx_bf16out != null and has_red_bf16);
                    used_bf16_down_out = use_bf16_out;
                    const gather_pipe = if (mlp_norm_is_bf16)
                        &self.kernels.moe_gather_bf16_to_bf16.?
                    else
                        &self.kernels.moe_gather_x_bf16.?;
                    enc.dispatchThreadgroupsFast(
                        gather_pipe,
                        .{ m * K, 1, 1 },
                        .{ 256, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 1 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 2 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 3)},
                    );
                    enc.memoryBarrier();
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_w13_dirx.?,
                        sb,
                        S.moe_indirect_w13,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.memoryBarrier();
                    const w2_pipe = if (use_bf16_out) &self.kernels.mxfp8_moe_grouped_w2_dirx_bf16out.? else &self.kernels.mxfp8_moe_grouped_w2_dirx.?;
                    enc.dispatchThreadgroupsIndirectFast(
                        w2_pipe,
                        sb,
                        S.moe_indirect_w2,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                }
            } else if (has_v8_split_nvfp4 or has_v8_split_mxfp8) {
                // The split chunker emits multiple 16-row chunks for hot experts.
                enc.dispatchThreadgroupsFast(
                    &self.kernels.moe_group_tokens_v8_split.?,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.expert_ids, .index = 0 },
                        .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 1 },
                        .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 2 },
                        .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 3 },
                        .{ .buffer = sb, .offset = S.moe_indirect_w13, .index = 4 },
                        .{ .buffer = sb, .offset = S.moe_indirect_w2, .index = 5 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MoeGroupParams, &grp_p, 6)},
                );
                enc.memoryBarrier();
                used_bf16_down_out = true;

                // Top-k contains each expert at most once per token. HI chunks start at nine rows.
                if (has_v8_split_nvfp4) {
                    if (m > 8) enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_w13_v8_hi_bf16in.?,
                        sb,
                        S.moe_indirect_w13 + 16,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w13.outer), .offset = L.w13.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_w13_v8_lo_bf16in.?,
                        sb,
                        S.moe_indirect_w13,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w13.outer), .offset = L.w13.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                    enc.memoryBarrier();
                    if (m > 8) enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_w2_v8_hi_bf16out.?,
                        sb,
                        S.moe_indirect_w2 + 16,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w2.outer), .offset = L.w2.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_w2_v8_lo_bf16out.?,
                        sb,
                        S.moe_indirect_w2,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w2.outer), .offset = L.w2.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                } else {
                    if (m > 8) enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_w13_v8_hi_bf16in.?,
                        sb,
                        S.moe_indirect_w13 + 16,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_w13_v8_lo_bf16in.?,
                        sb,
                        S.moe_indirect_w13,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.memoryBarrier();
                    if (m > 8) enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_w2_v8_hi_bf16out.?,
                        sb,
                        S.moe_indirect_w2 + 16,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_w2_v8_lo_bf16out.?,
                        sb,
                        S.moe_indirect_w2,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                }
            } else if (has_v8_nvfp4 or has_v8_mxfp8) {
                // Single-dispatch register-blocked MoE.
                enc.dispatchThreadgroupsFast(
                    &self.kernels.moe_group_tokens_v8.?,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.expert_ids, .index = 0 },
                        .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 1 },
                        .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 2 },
                        .{ .buffer = sb, .offset = S.moe_indirect_w13, .index = 3 },
                        .{ .buffer = sb, .offset = S.moe_indirect_w2, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MoeGroupParams, &grp_p, 5)},
                );
                enc.memoryBarrier();

                if (has_v8_nvfp4) {
                    const has_red_bf16 = if (bf16_out) self.kernels.moe_weighted_reduce_bf16_io != null else self.kernels.moe_weighted_reduce_bf16 != null;
                    const use_bf16_w2 = (self.kernels.nvfp4_moe_grouped_w2_v8_bf16out != null and has_red_bf16);
                    used_bf16_down_out = use_bf16_w2;
                    const w13_pipe = if (mlp_norm_is_bf16)
                        &self.kernels.nvfp4_moe_grouped_w13_v8_bf16in.?
                    else
                        &self.kernels.nvfp4_moe_grouped_w13_v8.?;
                    enc.dispatchThreadgroupsIndirectFast(
                        w13_pipe,
                        sb,
                        S.moe_indirect_w13,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w13.outer), .offset = L.w13.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                    enc.memoryBarrier();
                    const w2_pipe = if (use_bf16_w2)
                        &self.kernels.nvfp4_moe_grouped_w2_v8_bf16out.?
                    else
                        &self.kernels.nvfp4_moe_grouped_w2_v8.?;
                    enc.dispatchThreadgroupsIndirectFast(
                        w2_pipe,
                        sb,
                        S.moe_indirect_w2,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w2.outer), .offset = L.w2.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                } else {
                    const has_red_bf16 = if (bf16_out) self.kernels.moe_weighted_reduce_bf16_io != null else self.kernels.moe_weighted_reduce_bf16 != null;
                    const use_bf16_w2 = (self.kernels.mxfp8_moe_grouped_w2_v8_bf16out != null and has_red_bf16);
                    used_bf16_down_out = use_bf16_w2;
                    const w13_pipe = if (mlp_norm_is_bf16)
                        &self.kernels.mxfp8_moe_grouped_w13_v8_bf16in.?
                    else
                        &self.kernels.mxfp8_moe_grouped_w13_v8.?;
                    enc.dispatchThreadgroupsIndirectFast(
                        w13_pipe,
                        sb,
                        S.moe_indirect_w13,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.memoryBarrier();
                    const w2_pipe = if (use_bf16_w2)
                        &self.kernels.mxfp8_moe_grouped_w2_v8_bf16out.?
                    else
                        &self.kernels.mxfp8_moe_grouped_w2_v8.?;
                    enc.dispatchThreadgroupsIndirectFast(
                        w2_pipe,
                        sb,
                        S.moe_indirect_w2,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                }
            } else if (has_split_nvfp4 or has_split_mxfp8) {
                // Wave 6 split-bucket grouped MoE (`2 <= m < 64`): cnt=1..3 runs high-occupancy 4-row/TG `*_lo`
                // concurrently with cnt>=4 NAX `*_grouped_*` (zero barrier between lo and hi!).
                enc.dispatchThreadgroupsFast(
                    &self.kernels.moe_group_tokens_split.?,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.expert_ids, .index = 0 },
                        .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 1 },
                        .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 2 },
                        .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 3 },
                        .{ .buffer = sb, .offset = S.moe_indirect_w13, .index = 4 },
                        .{ .buffer = sb, .offset = S.moe_indirect_w2, .index = 5 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MoeGroupParams, &grp_p, 6)},
                );
                enc.memoryBarrier();

                if (has_split_nvfp4) {
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_w13_lo.?,
                        sb,
                        S.moe_indirect_w13,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w13.outer), .offset = L.w13.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_gate_up_swiglu,
                        sb,
                        S.moe_indirect_w13 + 16,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w13.outer), .offset = L.w13.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                    enc.memoryBarrier();
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_w2_lo.?,
                        sb,
                        S.moe_indirect_w2,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w2.outer), .offset = L.w2.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.nvfp4_moe_grouped_down,
                        sb,
                        S.moe_indirect_w2 + 16,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w2.outer), .offset = L.w2.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                } else {
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_w13_lo.?,
                        sb,
                        S.moe_indirect_w13,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_gate_up_swiglu,
                        sb,
                        S.moe_indirect_w13 + 16,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.memoryBarrier();
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_w2_lo.?,
                        sb,
                        S.moe_indirect_w2,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.dispatchThreadgroupsIndirectFast(
                        &self.kernels.mxfp8_moe_grouped_down,
                        sb,
                        S.moe_indirect_w2 + 16,
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_chunk_meta_hi, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_down_out, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                }
            } else {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.moe_group_tokens,
                    .{ 1, 1, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.expert_ids, .index = 0 },
                        .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 1 },
                        .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 2 },
                        .{ .buffer = sb, .offset = S.moe_indirect_w13, .index = 3 },
                        .{ .buffer = sb, .offset = S.moe_indirect_w2, .index = 4 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MoeGroupParams, &grp_p, 5)},
                );
                enc.memoryBarrier();

                switch (L.w13.format) {
                    .nvfp4 => {
                        enc.dispatchThreadgroupsIndirectFast(
                            &self.kernels.nvfp4_moe_grouped_gate_up_swiglu,
                            sb,
                            S.moe_indirect_w13,
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                                .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                                .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                                .{ .buffer = self.wBuf(L.w13.outer), .offset = L.w13.outer.off, .index = 3 },
                                .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                                .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                                .{ .buffer = sb, .offset = S.moe_mid, .index = 6 },
                            },
                            &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                        );
                        enc.memoryBarrier();
                        enc.dispatchThreadgroupsIndirectFast(
                            &self.kernels.nvfp4_moe_grouped_down,
                            sb,
                            S.moe_indirect_w2,
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                                .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                                .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                                .{ .buffer = self.wBuf(L.w2.outer), .offset = L.w2.outer.off, .index = 3 },
                                .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 4 },
                                .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 5 },
                                .{ .buffer = sb, .offset = S.moe_down_out, .index = 6 },
                            },
                            &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                        );
                    },
                    .mxfp8 => {
                        enc.dispatchThreadgroupsIndirectFast(
                            &self.kernels.mxfp8_moe_grouped_gate_up_swiglu,
                            sb,
                            S.moe_indirect_w13,
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                                .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                                .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                                .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                                .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                                .{ .buffer = sb, .offset = S.moe_mid, .index = 5 },
                            },
                            &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                        );
                        enc.memoryBarrier();
                        enc.dispatchThreadgroupsIndirectFast(
                            &self.kernels.mxfp8_moe_grouped_down,
                            sb,
                            S.moe_indirect_w2,
                            .{ 128, 1, 1 },
                            &.{
                                .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                                .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                                .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                                .{ .buffer = sb, .offset = S.moe_sorted_mt, .index = 3 },
                                .{ .buffer = sb, .offset = S.moe_chunk_meta, .index = 4 },
                                .{ .buffer = sb, .offset = S.moe_down_out, .index = 5 },
                            },
                            &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                        );
                    },
                    .bf16 => unreachable,
                }
            }
            if (batched_decode and bf16_out and used_bf16_down_out and K == 8 and
                self.kernels.moe_reduce8_short_conv_batched_bf16_io != null) return true;
            enc.memoryBarrier();

            const h4 = H / 4;
            const reduce_pipe = if (bf16_out and used_bf16_down_out)
                &self.kernels.moe_weighted_reduce_bf16_io.?
            else if (used_bf16_down_out)
                &self.kernels.moe_weighted_reduce_bf16.?
            else
                &self.kernels.moe_weighted_reduce;
            enc.dispatchThreadsFast(
                reduce_pipe,
                .{ h4, m, 1 },
                .{ @min(@as(u64, 256), h4), 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.moe_down_out, .index = 0 },
                    .{ .buffer = sb, .offset = S.expert_weights, .index = 1 },
                    .{ .buffer = sb, .offset = S.moe_out, .index = 2 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 3)},
            );
        } else {
            switch (L.w13.format) {
                .nvfp4 => {
                    const w13_pipe = if (mlp_norm_is_bf16 and self.kernels.nvfp4_moe_gate_up_swiglu_bf16in != null)
                        &self.kernels.nvfp4_moe_gate_up_swiglu_bf16in.?
                    else
                        &self.kernels.nvfp4_moe_gate_up_swiglu;
                    enc.dispatchThreadgroupsFast(
                        w13_pipe,
                        .{ (I + 3) / 4, m * K, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w13.outer), .offset = L.w13.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                    enc.memoryBarrier();
                    const w2_pipe = if (bf16_out and self.kernels.nvfp4_moe_down_combine_bf16out != null)
                        &self.kernels.nvfp4_moe_down_combine_bf16out.?
                    else
                        &self.kernels.nvfp4_moe_down_combine;
                    enc.dispatchThreadgroupsFast(
                        w2_pipe,
                        .{ (H + 3) / 4, m, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = self.wBuf(L.w2.outer), .offset = L.w2.outer.off, .index = 3 },
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 4 },
                            .{ .buffer = sb, .offset = S.expert_weights, .index = 5 },
                            .{ .buffer = sb, .offset = S.moe_out, .index = 6 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 7)},
                    );
                },
                .mxfp8 => {
                    const w13_pipe = if (mlp_norm_is_bf16 and self.kernels.mxfp8_moe_gate_up_swiglu_bf16in != null)
                        &self.kernels.mxfp8_moe_gate_up_swiglu_bf16in.?
                    else
                        &self.kernels.mxfp8_moe_gate_up_swiglu;
                    enc.dispatchThreadgroupsFast(
                        w13_pipe,
                        .{ (I + 3) / 4, m * K, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w13.scale), .offset = L.w13.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 4 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 5)},
                    );
                    enc.memoryBarrier();
                    const w2_pipe = if (bf16_out and self.kernels.mxfp8_moe_down_combine_bf16out != null)
                        &self.kernels.mxfp8_moe_down_combine_bf16out.?
                    else
                        &self.kernels.mxfp8_moe_down_combine;
                    enc.dispatchThreadgroupsFast(
                        w2_pipe,
                        .{ (H + 3) / 4, m, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = self.wBuf(L.w2.scale), .offset = L.w2.scale.off, .index = 2 },
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 3 },
                            .{ .buffer = sb, .offset = S.expert_weights, .index = 4 },
                            .{ .buffer = sb, .offset = S.moe_out, .index = 5 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 6)},
                    );
                },
                .bf16 => {
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.bf16_moe_gate_up_swiglu,
                        .{ (I + 3) / 4, m * K, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.mlp_norm, .index = 0 },
                            .{ .buffer = self.wBuf(L.w13.weight), .offset = L.w13.weight.off, .index = 1 },
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 2 },
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 3 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 4)},
                    );
                    enc.memoryBarrier();
                    enc.dispatchThreadgroupsFast(
                        &self.kernels.bf16_moe_down_combine,
                        .{ (H + 3) / 4, m, 1 },
                        .{ 128, 1, 1 },
                        &.{
                            .{ .buffer = sb, .offset = S.moe_mid, .index = 0 },
                            .{ .buffer = self.wBuf(L.w2.weight), .offset = L.w2.weight.off, .index = 1 },
                            .{ .buffer = sb, .offset = S.expert_ids, .index = 2 },
                            .{ .buffer = sb, .offset = S.expert_weights, .index = 3 },
                            .{ .buffer = sb, .offset = S.moe_out, .index = 4 },
                        },
                        &.{BytesBinding.fromValue(kernels_mod.MoeParams, &moe_p, 5)},
                    );
                },
            }
        }
        return false;
    }

    fn encodeMessageGateTripleBf16WithNorm(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        h0_off: u64,
        h1_off: u64,
        h2_off: u64,
        m0_off: u64,
        m1_off: u64,
        m2_off: u64,
        c0: weights_mod.MessageGateOffsets,
        c1: weights_mod.MessageGateOffsets,
        c2: weights_mod.MessageGateOffsets,
        n0: TensorRef,
        n1: TensorRef,
        n2: TensorRef,
        tmp0_off: u64,
        tmp1_off: u64,
        tmp2_off: u64,
        out0_off: u64,
        out1_off: u64,
        out2_off: u64,
        m: usize,
    ) void {
        const H = self.cfg.hidden_size;
        const GR = self.cfg.gate_rank;
        const S = self.scratch;
        const sb = &self.scratch_buf;
        const gp = kernels_mod.MessageGateParams{
            .m = @intCast(m),
            .dim = @intCast(H),
            .rank = @intCast(GR),
            .eps = self.cfg.rms_norm_eps,
        };
        const h_offs = [3]u64{ h0_off, h1_off, h2_off };
        const m_offs = [3]u64{ m0_off, m1_off, m2_off };
        const mid_offs = [3]u64{ S.gate_mid_0, S.gate_mid_1, S.gate_mid_2 };
        const tmp_offs = [3]u64{ tmp0_off, tmp1_off, tmp2_off };
        const out_offs = [3]u64{ out0_off, out1_off, out2_off };
        const ctrls = [3]weights_mod.MessageGateOffsets{ c0, c1, c2 };
        const norms = [3]TensorRef{ n0, n1, n2 };

        if (m >= 48) {
            for (0..3) |i| {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_prep_down_bf16in.?,
                    .{ (GR + 63) / 64, (m + 31) / 32, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                        .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                        .{ .buffer = self.wBuf(ctrls[i].down), .offset = ctrls[i].down.off, .index = 2 },
                        .{ .buffer = sb, .offset = mid_offs[i], .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
                );
            }
        } else {
            for (0..3) |i| {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_prep_down_smallm_bf16in.?,
                    .{ GR, 1, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                        .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                        .{ .buffer = self.wBuf(ctrls[i].down), .offset = ctrls[i].down.off, .index = 2 },
                        .{ .buffer = sb, .offset = mid_offs[i], .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
                );
            }
        }
        enc.memoryBarrier();

        for (0..3) |i| {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_combine_nax_bf16_io.?,
                .{ (H + 63) / 64, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                    .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                    .{ .buffer = sb, .offset = mid_offs[i], .index = 2 },
                    .{ .buffer = self.wBuf(ctrls[i].forget), .offset = ctrls[i].forget.off, .index = 3 },
                    .{ .buffer = self.wBuf(ctrls[i].gain), .offset = ctrls[i].gain.off, .index = 4 },
                    .{ .buffer = sb, .offset = tmp_offs[i], .index = 5 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 6)},
            );
        }
        enc.memoryBarrier();
        for (0..3) |i| {
            self.kernels.encodeRmsNormBf16Io(enc, sb, tmp_offs[i], self.wBuf(norms[i]), norms[i].off, sb, out_offs[i], @intCast(m), @intCast(H), self.cfg.rms_norm_eps);
        }
        enc.memoryBarrier();
    }

    fn encodeMessageGateSingleBf16WithNorm(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        hidden_off: u64,
        msg_off: u64,
        ctrl: weights_mod.MessageGateOffsets,
        norm_w: TensorRef,
        tmp_off: u64,
        out_off: u64,
        m: usize,
    ) void {
        const H = self.cfg.hidden_size;
        const GR = self.cfg.gate_rank;
        const S = self.scratch;
        const sb = &self.scratch_buf;
        const gp = kernels_mod.MessageGateParams{
            .m = @intCast(m),
            .dim = @intCast(H),
            .rank = @intCast(GR),
            .eps = self.cfg.rms_norm_eps,
        };
        if (m >= 48) {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_prep_down_bf16in.?,
                .{ (GR + 63) / 64, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                    .{ .buffer = sb, .offset = msg_off, .index = 1 },
                    .{ .buffer = self.wBuf(ctrl.down), .offset = ctrl.down.off, .index = 2 },
                    .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
            );
        } else {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_prep_down_smallm_bf16in.?,
                .{ GR, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                    .{ .buffer = sb, .offset = msg_off, .index = 1 },
                    .{ .buffer = self.wBuf(ctrl.down), .offset = ctrl.down.off, .index = 2 },
                    .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
            );
        }
        enc.memoryBarrier();

        enc.dispatchThreadgroupsFast(
            &self.kernels.message_gate_combine_nax_bf16_io.?,
            .{ (H + 63) / 64, (m + 31) / 32, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                .{ .buffer = sb, .offset = msg_off, .index = 1 },
                .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 2 },
                .{ .buffer = self.wBuf(ctrl.forget), .offset = ctrl.forget.off, .index = 3 },
                .{ .buffer = self.wBuf(ctrl.gain), .offset = ctrl.gain.off, .index = 4 },
                .{ .buffer = sb, .offset = tmp_off, .index = 5 },
            },
            &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 6)},
        );
        enc.memoryBarrier();
        self.kernels.encodeRmsNormBf16Io(enc, sb, tmp_off, self.wBuf(norm_w), norm_w.off, sb, out_off, @intCast(m), @intCast(H), self.cfg.rms_norm_eps);
        enc.memoryBarrier();
    }

    fn encodeMessageGateTriple(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        h0_off: u64,
        h1_off: u64,
        h2_off: u64,
        m0_off: u64,
        m1_off: u64,
        m2_off: u64,
        c0: weights_mod.MessageGateOffsets,
        c1: weights_mod.MessageGateOffsets,
        c2: weights_mod.MessageGateOffsets,
        o0_off: u64,
        o1_off: u64,
        o2_off: u64,
        m: usize,
    ) !void {
        const H = self.cfg.hidden_size;
        const GR = self.cfg.gate_rank;
        const S = self.scratch;
        const sb = &self.scratch_buf;
        const gp = kernels_mod.MessageGateParams{
            .m = @intCast(m),
            .dim = @intCast(H),
            .rank = @intCast(GR),
            .eps = self.cfg.rms_norm_eps,
        };
        const h_offs = [3]u64{ h0_off, h1_off, h2_off };
        const m_offs = [3]u64{ m0_off, m1_off, m2_off };
        const p_offs = [3]u64{ S.gate_pair_0, S.gate_pair_1, S.gate_pair_2 };
        const mid_offs = [3]u64{ S.gate_mid_0, S.gate_mid_1, S.gate_mid_2 };
        const o_offs = [3]u64{ o0_off, o1_off, o2_off };
        const ctrls = [3]weights_mod.MessageGateOffsets{ c0, c1, c2 };

        if (m >= 48 and self.kernels.message_gate_prep_down_f32 != null) {
            for (0..3) |i| {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_prep_down_f32.?,
                    .{ (GR + 63) / 64, (m + 31) / 32, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                        .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                        .{ .buffer = self.wBuf(ctrls[i].down), .offset = ctrls[i].down.off, .index = 2 },
                        .{ .buffer = sb, .offset = mid_offs[i], .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
                );
            }
            enc.memoryBarrier();
        } else if (m < 48 and self.kernels.message_gate_prep_down_smallm_f32 != null) {
            for (0..3) |i| {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_prep_down_smallm_f32.?,
                    .{ GR, 1, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                        .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                        .{ .buffer = self.wBuf(ctrls[i].down), .offset = ctrls[i].down.off, .index = 2 },
                        .{ .buffer = sb, .offset = mid_offs[i], .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
                );
            }
            enc.memoryBarrier();
        } else {
            for (0..3) |i| {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_prepare_pair,
                    .{ m, 2, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                        .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                        .{ .buffer = sb, .offset = p_offs[i], .index = 2 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 3)},
                );
            }
            enc.memoryBarrier();

            for (0..3) |i| {
                try self.kernels.encodeLinear(enc, sb, p_offs[i], self.wBuf(ctrls[i].down), ctrls[i].down.off, null, 0, null, 0, sb, mid_offs[i], @intCast(m), @intCast(GR), @intCast(2 * H), 0.0);
            }
            enc.memoryBarrier();
        }

        for (0..3) |i| {
            const bufs = [_]metal.BufferBinding{
                .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                .{ .buffer = sb, .offset = mid_offs[i], .index = 2 },
                .{ .buffer = self.wBuf(ctrls[i].forget), .offset = ctrls[i].forget.off, .index = 3 },
                .{ .buffer = self.wBuf(ctrls[i].gain), .offset = ctrls[i].gain.off, .index = 4 },
                .{ .buffer = sb, .offset = o_offs[i], .index = 5 },
            };
            const bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 6)};
            if (self.kernels.message_gate_combine_nax != null) {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_combine_nax.?,
                    .{ (H + 63) / 64, (m + 31) / 32, 1 },
                    .{ 128, 1, 1 },
                    &bufs,
                    &bytes,
                );
            } else {
                enc.dispatchThreadsFast(
                    &self.kernels.message_gate_combine,
                    .{ H, m, 1 },
                    .{ @min(@as(u64, 256), H), 1, 1 },
                    &bufs,
                    &bytes,
                );
            }
        }
        enc.memoryBarrier();
    }

    fn encodeMessageGateSingle(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        hidden_off: u64,
        msg_off: u64,
        ctrl: weights_mod.MessageGateOffsets,
        out_off: u64,
        m: usize,
    ) !void {
        const H = self.cfg.hidden_size;
        const GR = self.cfg.gate_rank;
        const S = self.scratch;
        const sb = &self.scratch_buf;
        const gp = kernels_mod.MessageGateParams{
            .m = @intCast(m),
            .dim = @intCast(H),
            .rank = @intCast(GR),
            .eps = self.cfg.rms_norm_eps,
        };
        if (m >= 48 and self.kernels.message_gate_prep_down_f32 != null) {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_prep_down_f32.?,
                .{ (GR + 63) / 64, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                    .{ .buffer = sb, .offset = msg_off, .index = 1 },
                    .{ .buffer = self.wBuf(ctrl.down), .offset = ctrl.down.off, .index = 2 },
                    .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
            );
            enc.memoryBarrier();
        } else if (m < 48 and self.kernels.message_gate_prep_down_smallm_f32 != null) {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_prep_down_smallm_f32.?,
                .{ GR, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                    .{ .buffer = sb, .offset = msg_off, .index = 1 },
                    .{ .buffer = self.wBuf(ctrl.down), .offset = ctrl.down.off, .index = 2 },
                    .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
            );
            enc.memoryBarrier();
        } else {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_prepare_pair,
                .{ m, 2, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                    .{ .buffer = sb, .offset = msg_off, .index = 1 },
                    .{ .buffer = sb, .offset = S.mlp_gate_pair, .index = 2 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 3)},
            );
            enc.memoryBarrier();
            try self.kernels.encodeLinear(enc, sb, S.mlp_gate_pair, self.wBuf(ctrl.down), ctrl.down.off, null, 0, null, 0, sb, S.mlp_gate_mid, @intCast(m), @intCast(GR), @intCast(2 * H), 0.0);
            enc.memoryBarrier();
        }
        const bufs = [_]metal.BufferBinding{
            .{ .buffer = sb, .offset = hidden_off, .index = 0 },
            .{ .buffer = sb, .offset = msg_off, .index = 1 },
            .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 2 },
            .{ .buffer = self.wBuf(ctrl.forget), .offset = ctrl.forget.off, .index = 3 },
            .{ .buffer = self.wBuf(ctrl.gain), .offset = ctrl.gain.off, .index = 4 },
            .{ .buffer = sb, .offset = out_off, .index = 5 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 6)};
        if (self.kernels.message_gate_combine_nax != null) {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_combine_nax.?,
                .{ (H + 63) / 64, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else {
            enc.dispatchThreadsFast(
                &self.kernels.message_gate_combine,
                .{ H, m, 1 },
                .{ @min(@as(u64, 256), H), 1, 1 },
                &bufs,
                &bytes,
            );
        }
        enc.memoryBarrier();
    }

    fn encodeMessageGateTripleFusedNorm(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        h0_off: u64,
        h1_off: u64,
        h2_off: u64,
        m0_off: u64,
        m1_off: u64,
        m2_off: u64,
        c0: weights_mod.MessageGateOffsets,
        c1: weights_mod.MessageGateOffsets,
        c2: weights_mod.MessageGateOffsets,
        n0: TensorRef,
        n1: TensorRef,
        n2: TensorRef,
        o0_off: u64,
        o1_off: u64,
        o2_off: u64,
        m: usize,
    ) !void {
        const H = self.cfg.hidden_size;
        const GR = self.cfg.gate_rank;
        const S = self.scratch;
        const sb = &self.scratch_buf;
        const gp = kernels_mod.MessageGateParams{
            .m = @intCast(m),
            .dim = @intCast(H),
            .rank = @intCast(GR),
            .eps = self.cfg.rms_norm_eps,
        };
        const h_offs = [3]u64{ h0_off, h1_off, h2_off };
        const m_offs = [3]u64{ m0_off, m1_off, m2_off };
        const p_offs = [3]u64{ S.gate_pair_0, S.gate_pair_1, S.gate_pair_2 };
        const mid_offs = [3]u64{ S.gate_mid_0, S.gate_mid_1, S.gate_mid_2 };
        const o_offs = [3]u64{ o0_off, o1_off, o2_off };
        const ctrls = [3]weights_mod.MessageGateOffsets{ c0, c1, c2 };
        const norms = [3]TensorRef{ n0, n1, n2 };

        if (m >= 48 and self.kernels.message_gate_prep_down_f32 != null) {
            for (0..3) |i| {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_prep_down_f32.?,
                    .{ (GR + 63) / 64, (m + 31) / 32, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                        .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                        .{ .buffer = self.wBuf(ctrls[i].down), .offset = ctrls[i].down.off, .index = 2 },
                        .{ .buffer = sb, .offset = mid_offs[i], .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
                );
            }
            enc.memoryBarrier();
        } else if (m < 48 and self.kernels.message_gate_prep_down_smallm_f32 != null) {
            for (0..3) |i| {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_prep_down_smallm_f32.?,
                    .{ GR, 1, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                        .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                        .{ .buffer = self.wBuf(ctrls[i].down), .offset = ctrls[i].down.off, .index = 2 },
                        .{ .buffer = sb, .offset = mid_offs[i], .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
                );
            }
            enc.memoryBarrier();
        } else {
            for (0..3) |i| {
                enc.dispatchThreadgroupsFast(
                    &self.kernels.message_gate_prepare_pair,
                    .{ m, 2, 1 },
                    .{ 256, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                        .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                        .{ .buffer = sb, .offset = p_offs[i], .index = 2 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 3)},
                );
            }
            enc.memoryBarrier();

            for (0..3) |i| {
                try self.kernels.encodeLinear(enc, sb, p_offs[i], self.wBuf(ctrls[i].down), ctrls[i].down.off, null, 0, null, 0, sb, mid_offs[i], @intCast(m), @intCast(GR), @intCast(2 * H), 0.0);
            }
            enc.memoryBarrier();
        }

        const fused_pipe = &self.kernels.message_gate_combine_rmsnorm.?;
        for (0..3) |i| {
            enc.dispatchThreadgroupsFast(
                fused_pipe,
                .{ m, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = h_offs[i], .index = 0 },
                    .{ .buffer = sb, .offset = m_offs[i], .index = 1 },
                    .{ .buffer = sb, .offset = mid_offs[i], .index = 2 },
                    .{ .buffer = self.wBuf(ctrls[i].forget), .offset = ctrls[i].forget.off, .index = 3 },
                    .{ .buffer = self.wBuf(ctrls[i].gain), .offset = ctrls[i].gain.off, .index = 4 },
                    .{ .buffer = self.wBuf(norms[i]), .offset = norms[i].off, .index = 5 },
                    .{ .buffer = sb, .offset = o_offs[i], .index = 6 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 7)},
            );
        }
        enc.memoryBarrier();
    }

    fn encodeMessageGateSingleFusedNorm(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        hidden_off: u64,
        msg_off: u64,
        ctrl: weights_mod.MessageGateOffsets,
        norm_w: TensorRef,
        out_off: u64,
        m: usize,
    ) !void {
        const H = self.cfg.hidden_size;
        const GR = self.cfg.gate_rank;
        const S = self.scratch;
        const sb = &self.scratch_buf;
        const gp = kernels_mod.MessageGateParams{
            .m = @intCast(m),
            .dim = @intCast(H),
            .rank = @intCast(GR),
            .eps = self.cfg.rms_norm_eps,
        };
        if (m >= 48 and self.kernels.message_gate_prep_down_f32 != null) {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_prep_down_f32.?,
                .{ (GR + 63) / 64, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                    .{ .buffer = sb, .offset = msg_off, .index = 1 },
                    .{ .buffer = self.wBuf(ctrl.down), .offset = ctrl.down.off, .index = 2 },
                    .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
            );
            enc.memoryBarrier();
        } else if (m < 48 and self.kernels.message_gate_prep_down_smallm_f32 != null) {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_prep_down_smallm_f32.?,
                .{ GR, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                    .{ .buffer = sb, .offset = msg_off, .index = 1 },
                    .{ .buffer = self.wBuf(ctrl.down), .offset = ctrl.down.off, .index = 2 },
                    .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 3 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 4)},
            );
            enc.memoryBarrier();
        } else {
            enc.dispatchThreadgroupsFast(
                &self.kernels.message_gate_prepare_pair,
                .{ m, 2, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                    .{ .buffer = sb, .offset = msg_off, .index = 1 },
                    .{ .buffer = sb, .offset = S.mlp_gate_pair, .index = 2 },
                },
                &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 3)},
            );
            enc.memoryBarrier();
            try self.kernels.encodeLinear(enc, sb, S.mlp_gate_pair, self.wBuf(ctrl.down), ctrl.down.off, null, 0, null, 0, sb, S.mlp_gate_mid, @intCast(m), @intCast(GR), @intCast(2 * H), 0.0);
            enc.memoryBarrier();
        }
        enc.dispatchThreadgroupsFast(
            &self.kernels.message_gate_combine_rmsnorm.?,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = sb, .offset = hidden_off, .index = 0 },
                .{ .buffer = sb, .offset = msg_off, .index = 1 },
                .{ .buffer = sb, .offset = S.mlp_gate_mid, .index = 2 },
                .{ .buffer = self.wBuf(ctrl.forget), .offset = ctrl.forget.off, .index = 3 },
                .{ .buffer = self.wBuf(ctrl.gain), .offset = ctrl.gain.off, .index = 4 },
                .{ .buffer = self.wBuf(norm_w), .offset = norm_w.off, .index = 5 },
                .{ .buffer = sb, .offset = out_off, .index = 6 },
            },
            &.{BytesBinding.fromValue(kernels_mod.MessageGateParams, &gp, 7)},
        );
        enc.memoryBarrier();
    }

    pub fn logitsSlice(self: *const Inkling2Session, row: usize) ![]const f32 {
        const V = self.cfg.unpadded_vocab_size;
        const all = try self.logits_buf.asSliceConst(f32);
        return all[row * V ..][0..V];
    }

    pub fn logitsSliceMut(self: *Inkling2Session, row: usize) ![]f32 {
        const V = self.cfg.unpadded_vocab_size;
        const all = try self.logits_buf.asSliceMut(f32);
        return all[row * V ..][0..V];
    }

    fn readGpuArgmax(self: *const Inkling2Session, row: usize) !u32 {
        const flags = try self.argmax_flags_buf.asSliceConst(u32);
        if ((flags[row] & 1) != 0) return error.NonFiniteLogits;
        const ids = try self.argmax_ids_buf.asSliceConst(u32);
        return ids[row];
    }

    /// Prefills a prompt, returning the number of prompt tokens served from the hybrid KV+ShortConv prefix cache.
    fn prefillInternal(
        self: *Inkling2Session,
        prompt_tokens: []const u32,
        image_embeds: ?[]const f32,
        ingest_dflash2_in: bool,
        ingest_dspark_in: bool,
        unembed_mode: UnembedMode,
        allow_prefix_cache_in: bool,
        image_hash: u64,
        decode_headroom: usize,
    ) !usize {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (prompt_tokens.len > self.max_seq) return error.ContextLengthExceeded;
        const allow_prefix_cache = allow_prefix_cache_in and (self.prefix_ckpt_max_slots > 0);
        const H = self.cfg.hidden_size;
        const ingest_dflash2 = ingest_dflash2_in and self.dflash2 != null and self.taps_buf != null;
        const ingest_dspark = ingest_dspark_in and self.dspark != null and self.taps_buf != null;
        const capture_taps = ingest_dflash2 or ingest_dspark;
        const num_img_toks: usize = if (image_embeds) |ie| ie.len / H else 0;
        const has_images = (num_img_toks > 0);

        // Check hybrid KV + ShortConv prefix cache hit (text-only OR same-image multi-turn!)
        var cached_prefix: usize = 0;
        var restore_ckpt: ?PrefixCheckpoint = null;
        if (allow_prefix_cache) {
            if (self.findBestPrefixCheckpoint(prompt_tokens, capture_taps, has_images, image_hash)) |ckpt| {
                cached_prefix = ckpt.pos;
                restore_ckpt = ckpt;
            }
        }

        if (restore_ckpt) |ckpt| {
            self.pos = ckpt.pos;
            self.sconv_needs_zero = false;
            self.setSlotConvRollback(0, -1);
            self.clearSlotPendingDspark(0);
            if (self.dflash2) |*df| {
                df.rollbackTo(ckpt.pos);
            }
            if (self.dspark) |*d| {
                d.rollbackTo(ckpt.pos);
            }
            self.invalidateSlotCheckpointsAbove(0, ckpt.pos);
            self.cached_len = ckpt.pos;
            if (self.cached_dspark_len > ckpt.pos) self.cached_dspark_len = ckpt.pos;
            try self.suffix.startNewTurn();
        } else {
            try self.reset();
        }

        const start_offset = cached_prefix;
        const rem_tokens = prompt_tokens[start_offset..];

        // Exact-match 0-rem prefix cache hit (`cached_prefix == prompt_tokens.len`):
        // Restores GPU ShortConv (+ DSpark newest_buf) and runs ONLY 1-token unembed on saved 9 KB `final_h`!
        if (rem_tokens.len == 0) {
            const ckpt = restore_ckpt.?;
            const slot_bytes = self.sconv_slot_bytes;
            const h_bytes: u64 = @intCast(H * 4);
            const fh_off: u64 = @as(u64, ckpt.slot) * h_bytes;
            const S = self.scratch;
            const sb = &self.scratch_buf;

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            enc.copyBuffer(&self.prefix_sconv_pool.?, @as(u64, ckpt.slot) * slot_bytes, &self.sconv_buf, 0, slot_bytes);
            if (capture_taps and ckpt.has_dspark_newest and self.dspark != null and self.prefix_dspark_newest_pool != null) {
                enc.copyBuffer(&self.prefix_dspark_newest_pool.?, fh_off, &self.dspark.?.newest_buf, 0, h_bytes);
            }
            enc.blitBarrier();
            if (self.weights.hint8 != null) {
                self.encodeUnembedHint8FromBuf(&enc, &self.prefix_final_h_pool.?, fh_off, 1, unembed_mode);
            } else switch (unembed_mode) {
                .none => {},
                .greedy_argmax => {
                    self.kernels.encodeUnembedArgmax(
                        &enc,
                        &self.prefix_final_h_pool.?,
                        fh_off,
                        &self.weights.trunk_buf,
                        self.weights.unembed_off,
                        sb,
                        S.unembed_partial_vals,
                        sb,
                        S.unembed_partial_ids,
                        sb,
                        S.unembed_partial_flags,
                        &self.argmax_ids_buf,
                        0,
                        &self.argmax_vals_buf,
                        0,
                        &self.argmax_flags_buf,
                        0,
                        1,
                        @intCast(self.cfg.unpadded_vocab_size),
                        @intCast(H),
                        0,
                    );
                },
                .logits => {
                    try self.kernels.encodeLinear(
                        &enc,
                        &self.prefix_final_h_pool.?,
                        fh_off,
                        &self.weights.trunk_buf,
                        self.weights.unembed_off,
                        null,
                        0,
                        null,
                        0,
                        &self.logits_buf,
                        0,
                        1,
                        @intCast(self.cfg.unpadded_vocab_size),
                        @intCast(H),
                        self.cfg.final_logit_softcapping,
                    );
                },
                .topk_sumexp => |tk| {
                    try self.kernels.encodeLinear(
                        &enc,
                        &self.prefix_final_h_pool.?,
                        fh_off,
                        &self.weights.trunk_buf,
                        self.weights.unembed_off,
                        null,
                        0,
                        null,
                        0,
                        &self.logits_buf,
                        0,
                        1,
                        @intCast(self.cfg.unpadded_vocab_size),
                        @intCast(H),
                        self.cfg.final_logit_softcapping,
                    );
                    enc.memoryBarrier();
                    self.kernels.encodeTopkSumexpRows(
                        &enc,
                        &self.logits_buf,
                        0,
                        &self.topk_ids_buf,
                        0,
                        &self.topk_vals_buf,
                        0,
                        &self.topk_flags_buf,
                        0,
                        &self.topk_sum_exp_buf,
                        0,
                        1,
                        @intCast(self.cfg.unpadded_vocab_size),
                        tk.top_k,
                        tk.inv_temp,
                    );
                },
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "inkling2_prefill_exact_hit");
            try self.suffix.appendTokens(prompt_tokens);
            return cached_prefix;
        }

        // Pre-size KV caches with bounded decode headroom so prompts right below a power-of-2
        // boundary (e.g. 16,345t -> 16,384) never trigger a mid-decode KV grow + CB invalidation stall!
        const kv_target = @min(self.max_seq, prompt_tokens.len + @min(decode_headroom, 512));
        try self.ensureKvCap(kv_target);
        if (ingest_dspark) {
            if (self.dspark) |*d| try d.ensureKvCap(kv_target);
        }
        if (ingest_dflash2) {
            if (self.dflash2) |*df| try df.ensureKvCap(kv_target);
        }
        var prefill_scratch = try self.acquirePrefillScratch(@min(rem_tokens.len, self.max_chunk_cap));
        defer prefill_scratch.release(self);
        const chunk_cap = self.scratch_chunk_cap;

        const tok_dst = try self.tok_ids_buf.asSliceMut(u32);
        @memcpy(tok_dst[0..rem_tokens.len], rem_tokens);

        // Count image tokens already skipped inside `prompt_tokens[0..start_offset]`
        var img_cursor: usize = 0;
        var rem_has_img = false;
        if (has_images) {
            for (prompt_tokens[0..start_offset]) |t| {
                if (t == self.cfg.image_token_id and img_cursor < num_img_toks) img_cursor += 1;
            }
            for (rem_tokens) |t| {
                if (t == self.cfg.image_token_id) {
                    rem_has_img = true;
                    break;
                }
            }
        }

        // Single-CB prefill fast path (text-only OR multimodal turn where image tokens were prefix-cached!)
        const use_inpass_ckpts = allow_prefix_cache and self.hasInPassSconvCkptsForPrefill();
        const protected_slot: ?usize = if (restore_ckpt) |rc| rc.slot else null;
        if (!rem_has_img) {
            if (use_inpass_ckpts) try self.ensurePrefixPools();
            const pos_dst = try self.pos_buf.asSliceMut(u32);
            var offset: usize = 0;
            while (offset < rem_tokens.len) {
                const batch_start = offset;
                var n_chunks: usize = 0;
                var scan = offset;
                while (scan < rem_tokens.len and n_chunks < MAX_PREFILL_POS_SLOTS) {
                    const eff_cap = self.effectiveChunkCapForPos(start_offset + scan, chunk_cap);
                    const clen = nextPrefillChunkLenForMode(rem_tokens.len - scan, eff_cap, prompt_tokens.len, allow_prefix_cache, use_inpass_ckpts);
                    pos_dst[n_chunks] = @intCast(start_offset + scan);
                    n_chunks += 1;
                    scan += clen;
                }

                var cmd = try self.device.beginCommandBuffer();
                defer cmd.deinit();
                var enc = try cmd.beginComputeEncoderConcurrent();

                if (batch_start == 0) {
                    if (capture_taps) {
                        if (try self.encodeFlushAllPendingDsparkIngests(&enc)) {
                            enc.memoryBarrier();
                        }
                    }
                    if (restore_ckpt) |ckpt| {
                        const slot_bytes = self.sconv_slot_bytes;
                        enc.copyBuffer(&self.prefix_sconv_pool.?, @as(u64, ckpt.slot) * slot_bytes, &self.sconv_buf, 0, slot_bytes);
                        enc.blitBarrier();
                    }
                }

                var ci: usize = 0;
                while (ci < n_chunks) : (ci += 1) {
                    const abs_pos = start_offset + offset;
                    const eff_cap = self.effectiveChunkCapForPos(abs_pos, chunk_cap);
                    const chunk_len = nextPrefillChunkLenForMode(rem_tokens.len - offset, eff_cap, prompt_tokens.len, allow_prefix_cache, use_inpass_ckpts);
                    const is_last = (offset + chunk_len == rem_tokens.len);

                    var ckpt_plan = InPassCkptPlan{};
                    if (use_inpass_ckpts and self.hasInPassSconvCkptsForM(chunk_len)) {
                        const n_ck = planInPassCheckpoints(abs_pos, chunk_len, prompt_tokens.len, is_last, &ckpt_plan.tok_counts);
                        ckpt_plan.num_ckpts = n_ck;
                        for (0..n_ck) |k| {
                            const ck_pos = abs_pos + ckpt_plan.tok_counts[k];
                            ckpt_plan.slots[k] = @intCast(self.allocPrefixCheckpointSlot(ck_pos, false, false, protected_slot));
                        }
                    }

                    try self.encodeForwardChunk(
                        &enc,
                        @intCast(offset * 4),
                        @intCast(ci * 4),
                        false,
                        chunk_len,
                        abs_pos,
                        if (is_last) 1 else 0,
                        if (is_last) unembed_mode else .none,
                        false,
                        capture_taps,
                        0,
                        false,
                        if (ckpt_plan.num_ckpts > 0) &ckpt_plan else null,
                    );

                    if (capture_taps) {
                        enc.memoryBarrier();
                        if (ingest_dflash2) {
                            if (self.dflash2) |*df| {
                                try df.encodeIngestTaps(&enc, &self.taps_buf.?, self.scratch_chunk_cap, chunk_len, abs_pos);
                                df.ctx_len = abs_pos + chunk_len;
                            }
                        }
                        if (ingest_dspark) {
                            if (self.dspark) |*d| {
                                if (ingest_dflash2) enc.memoryBarrier();
                                try d.encodeIngestTaps(&enc, &self.taps_buf.?, self.scratch_chunk_cap, chunk_len, abs_pos);
                                d.ctx_len = abs_pos + chunk_len;
                            }
                        }
                        if (!is_last) enc.memoryBarrier();
                    }

                    if (allow_prefix_cache) {
                        const fh_off: ?u64 = if (is_last and unembed_mode != .none)
                            self.scratch.final_h + @as(u64, chunk_len - 1) * @as(u64, H) * 4
                        else
                            null;
                        try self.encodeSavePrefixCheckpointWithProtected(&enc, abs_pos + chunk_len, fh_off, is_last and capture_taps, protected_slot);
                    }

                    offset += chunk_len;
                }

                enc.end();
                _ = try cmd.commitAndWait(null, "inkling2_prefill");
            }

            self.pos = prompt_tokens.len;
            if (self.pos > self.max_written_pos) self.max_written_pos = self.pos;
            if (allow_prefix_cache) {
                @memcpy(self.cached_tokens[0..prompt_tokens.len], prompt_tokens);
                self.cached_len = prompt_tokens.len;
                self.cached_dspark_len = if (capture_taps) prompt_tokens.len else 0;
                self.cached_had_images = has_images;
                self.cached_image_hash = if (has_images) image_hash else 0;
            }
            try self.suffix.appendTokens(prompt_tokens);
            return cached_prefix;
        }

        // Multimodal prompt path (zero-copy image splice into `preloaded_emb_buf`; text tokens read BF16 embed on GPU!)
        self.cached_had_images = true;
        self.cached_image_hash = image_hash;
        const use_mm_inpass_ckpts = allow_prefix_cache and image_hash != 0 and self.hasInPassSconvCkptsForPrefill();
        if (use_mm_inpass_ckpts) try self.ensurePrefixPools();
        var preloaded_guard = try self.acquirePreloadedEmb(@min(rem_tokens.len, chunk_cap));
        defer preloaded_guard.release(self);

        var offset: usize = 0;
        while (offset < rem_tokens.len) {
            const abs_pos = start_offset + offset;
            const eff_cap = self.effectiveChunkCapForPos(abs_pos, chunk_cap);
            const chunk_len = nextPrefillChunkLenForMode(rem_tokens.len - offset, eff_cap, prompt_tokens.len, allow_prefix_cache and image_hash != 0, use_mm_inpass_ckpts);
            const chunk = rem_tokens[offset .. offset + chunk_len];
            const is_last = (offset + chunk_len == rem_tokens.len);

            var chunk_has_img = false;
            for (chunk) |t| {
                if (t == self.cfg.image_token_id) {
                    chunk_has_img = true;
                    break;
                }
            }

            if (chunk_has_img) {
                const emb_dst = try self.preloaded_emb_buf.asSliceMut(f32);
                var ci: usize = 0;
                while (ci < chunk.len and img_cursor < num_img_toks) {
                    if (chunk[ci] != self.cfg.image_token_id) {
                        ci += 1;
                        continue;
                    }
                    const run_start = ci;
                    const img_start = img_cursor;
                    while (ci < chunk.len and img_cursor < num_img_toks and chunk[ci] == self.cfg.image_token_id) {
                        ci += 1;
                        img_cursor += 1;
                    }
                    const run_n = ci - run_start;
                    @memcpy(
                        emb_dst[run_start * H ..][0 .. run_n * H],
                        image_embeds.?[img_start * H ..][0 .. run_n * H],
                    );
                }
            }

            const pos_dst = try self.pos_buf.asSliceMut(u32);
            pos_dst[0] = @intCast(abs_pos);

            var ckpt_plan = InPassCkptPlan{};
            if (use_mm_inpass_ckpts and self.hasInPassSconvCkptsForM(chunk_len)) {
                const n_ck = planInPassCheckpointsWithImages(abs_pos, chunk, prompt_tokens.len, is_last, self.cfg.image_token_id, has_images, &ckpt_plan.tok_counts);
                ckpt_plan.num_ckpts = n_ck;
                for (0..n_ck) |k| {
                    const ck_pos = abs_pos + ckpt_plan.tok_counts[k];
                    ckpt_plan.slots[k] = @intCast(self.allocPrefixCheckpointSlot(ck_pos, false, false, protected_slot));
                }
            }

            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            if (offset == 0) {
                if (capture_taps) {
                    if (try self.encodeFlushAllPendingDsparkIngests(&enc)) {
                        enc.memoryBarrier();
                    }
                }
                if (restore_ckpt) |ckpt| {
                    const slot_bytes = self.sconv_slot_bytes;
                    enc.copyBuffer(&self.prefix_sconv_pool.?, @as(u64, ckpt.slot) * slot_bytes, &self.sconv_buf, 0, slot_bytes);
                    enc.blitBarrier();
                }
            }
            try self.encodeForwardChunk(
                &enc,
                @intCast(offset * 4),
                0,
                chunk_has_img,
                chunk_len,
                abs_pos,
                if (is_last) 1 else 0,
                if (is_last) unembed_mode else .none,
                false,
                capture_taps,
                0,
                false,
                if (ckpt_plan.num_ckpts > 0) &ckpt_plan else null,
            );
            if (capture_taps) {
                enc.memoryBarrier();
                if (ingest_dflash2) {
                    if (self.dflash2) |*df| {
                        try df.encodeIngestTaps(&enc, &self.taps_buf.?, self.scratch_chunk_cap, chunk_len, abs_pos);
                        df.ctx_len = abs_pos + chunk_len;
                    }
                }
                if (ingest_dspark) {
                    if (self.dspark) |*d| {
                        if (ingest_dflash2) enc.memoryBarrier();
                        try d.encodeIngestTaps(&enc, &self.taps_buf.?, self.scratch_chunk_cap, chunk_len, abs_pos);
                        d.ctx_len = abs_pos + chunk_len;
                    }
                }
            }
            if (allow_prefix_cache and image_hash != 0) {
                const fh_off: ?u64 = if (is_last and unembed_mode != .none)
                    self.scratch.final_h + @as(u64, chunk_len - 1) * @as(u64, H) * 4
                else
                    null;
                try self.encodeSavePrefixCheckpointWithProtected(&enc, abs_pos + chunk_len, fh_off, is_last and capture_taps, protected_slot);
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "inkling2_prefill");
            self.pos = abs_pos + chunk_len;
            if (self.pos > self.max_written_pos) self.max_written_pos = self.pos;
            offset += chunk_len;
        }

        if (allow_prefix_cache and image_hash != 0) {
            @memcpy(self.cached_tokens[0..prompt_tokens.len], prompt_tokens);
            self.cached_len = prompt_tokens.len;
            self.cached_dspark_len = if (capture_taps) prompt_tokens.len else 0;
        }
        try self.suffix.appendTokens(prompt_tokens);
        return cached_prefix;
    }

    pub fn prefill(
        self: *Inkling2Session,
        prompt_tokens: []const u32,
        image_embeds: ?[]const f32,
        use_dspark: bool,
    ) !void {
        _ = try self.prefillInternal(prompt_tokens, image_embeds, use_dspark and self.dflash2 != null, use_dspark and self.dspark != null, .logits, false, 0, 256);
    }

    fn shouldStop(self: *const Inkling2Session, tok: u32, opts: GenerateOptions, generated_so_far: usize) bool {
        if (generated_so_far < opts.min_tokens) return false;
        if (!opts.ignore_eos and self.cfg.isStopToken(tok)) return true;
        for (opts.stop_tokens) |s| {
            if (tok == s) return true;
        }
        return false;
    }

    /// Generates up to `opts.max_new_tokens` tokens after `prompt_tokens`, invoking `on_token` for each emitted token.
    /// Supports exact lossless speculative decoding via native `DSpark` (`mtp.safetensors`), `SuffixDecoding`, or `auto` cascade,
    /// GPU argmax (skipping 0.8–12.8 MB/step CPU logits scans), zero-dispatch GPU ShortConv rollback, and hybrid prefix caching.
    pub fn generate(
        self: *Inkling2Session,
        prompt_tokens: []const u32,
        image_embeds: ?[]const f32,
        opts: GenerateOptions,
        out_tokens: *std.ArrayList(u32),
        on_token_ctx: ?*anyopaque,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) bool,
    ) !SessionStats {
        var stats = SessionStats{ .prompt_tokens = prompt_tokens.len };

        const want_dflash2 = (opts.draft_mode == .dflash2 or opts.draft_mode == .auto) and self.dflash2 != null and self.taps_buf != null;
        const want_dspark = !want_dflash2 and (opts.draft_mode == .dspark or opts.draft_mode == .auto) and self.dspark != null and self.taps_buf != null;
        const want_neural = want_dflash2 or want_dspark;
        const want_suffix = (opts.draft_mode == .suffix or opts.draft_mode == .auto);
        const fast_greedy = (opts.sampling.mode == .greedy and !opts.sampling.hasPenalties());
        const can_spec_stochastic = (opts.sampling.mode == .stochastic and !opts.sampling.hasPenalties() and
            (opts.sampling.top_k == null or opts.sampling.top_k.? <= MAX_TOPK));
        const can_spec = fast_greedy or can_spec_stochastic;
        const unembed_mode: UnembedMode = if (fast_greedy) .greedy_argmax else .logits;

        const t_prefill0 = monotonicNs();
        stats.cached_prompt_tokens = try self.prefillInternal(
            prompt_tokens,
            image_embeds,
            want_dflash2,
            want_dspark,
            unembed_mode,
            opts.use_prefix_cache,
            opts.image_hash,
            opts.max_new_tokens,
        );
        const t_prefill1 = monotonicNs();
        stats.prefill_ns = t_prefill1 -| t_prefill0;

        if (want_dflash2) self.dflash2.?.setSamplingMode(!fast_greedy);
        if (want_dspark) self.dspark.?.setSamplingMode(!fast_greedy);

        if (opts.max_new_tokens == 0) return stats;

        var samp = try generation.Sampler.init(opts.sampling);
        var penalties = generation.TokenPenaltyState{};
        defer penalties.deinit(self.allocator);
        if (opts.sampling.hasPenalties()) {
            try penalties.recordPromptTokens(self.allocator, prompt_tokens);
        }

        const t_dec0 = monotonicNs();

        // Sample first token from prefill's final output (GPU argmax for greedy, CPU sampler otherwise)
        var next_tok: u32 = if (fast_greedy)
            try self.readGpuArgmax(0)
        else blk: {
            const lrow = try self.logitsSliceMut(0);
            suppressForbiddenLogitsRow(lrow);
            break :blk try samp.sampleFullWithScratch(self.allocator, lrow, &penalties, null, &self.samp_scratch);
        };

        while (stats.generated_tokens < opts.max_new_tokens) {
            if (self.shouldStop(next_tok, opts, stats.generated_tokens)) break;

            try out_tokens.append(self.allocator, next_tok);
            stats.generated_tokens += 1;
            if (opts.sampling.hasPenalties()) {
                try penalties.recordGeneratedToken(self.allocator, next_tok);
            }
            try self.suffix.appendToken(next_tok);

            if (on_token) |cb| {
                if (!cb(on_token_ctx, next_tok)) break;
            }
            if (stats.generated_tokens >= opts.max_new_tokens) break;
            if (self.pos + 1 >= self.max_seq) break;

            // Choose speculative draft tokens (exact lossless verification in greedy & stochastic modes)
            var draft_buf: [MAX_VERIFY_TOKENS]u32 = undefined;
            var sparse_dists_buf: [dflash2_mod.MAX_DFLASH2_DRAFT_TOKENS]generation.speculative.SparseDraftDist = undefined;
            var has_sparse_dists = false;
            var draft_len: usize = 0;
            var draft_source: enum { none, suffix, dspark, dflash2 } = .none;
            var dspark_draft_ns: u64 = 0;

            const remaining = opts.max_new_tokens - stats.generated_tokens;
            const room = self.max_seq - self.pos - 1;
            const max_k = @min(@min(remaining -| 1, room), MAX_VERIFY_TOKENS - 1);

            if (can_spec and max_k >= 1) {
                if (want_suffix and max_k >= 2) {
                    const sp = if (want_dflash2)
                        proposeSuffixCascade(&self.suffix, @min(max_k, MAX_SUFFIX_DRAFT_TOKENS), @floatCast(self.dflash2.?.adaptive.expectedAccepted(self.dflash2.?.recommendedDraftLen(max_k))), can_spec_stochastic)
                    else if (want_dspark)
                        proposeSuffixCascade(&self.suffix, @min(max_k, MAX_SUFFIX_DRAFT_TOKENS), @floatCast(self.dspark.?.adaptive.expectedAccepted(self.dspark.?.recommendedDraftLen(max_k))), can_spec_stochastic)
                    else
                        self.suffix.propose(@min(max_k, MAX_SUFFIX_DRAFT_TOKENS));
                    if (sp.shouldUse()) {
                        draft_len = @min(sp.len, @min(max_k, MAX_SUFFIX_DRAFT_TOKENS));
                        @memcpy(draft_buf[0..draft_len], sp.slice()[0..draft_len]);
                        draft_source = .suffix;
                    }
                }
                if (draft_len == 0 and want_dflash2) {
                    const df_k = self.dflash2.?.recommendedDraftLen(max_k);
                    if (df_k > 0) {
                        const td0 = monotonicNs();
                        const pm = self.pending_dspark_m;
                        const psp = self.pending_dspark_start_pos;
                        self.clearPendingDsparkIngest();
                        if (can_spec_stochastic) {
                            draft_len = try self.dflash2.?.draftBlockStochasticWithIngestRowOff(
                                next_tok,
                                draft_buf[0..df_k],
                                &self.taps_buf.?,
                                self.scratch_chunk_cap,
                                0,
                                pm,
                                psp,
                                opts.sampling,
                                &samp.rng,
                                &sparse_dists_buf,
                            );
                            has_sparse_dists = (draft_len > 0);
                        } else {
                            draft_len = try self.dflash2.?.draftBlockFixedWithIngest(
                                next_tok,
                                draft_buf[0..df_k],
                                &self.taps_buf.?,
                                self.scratch_chunk_cap,
                                pm,
                                psp,
                            );
                        }
                        dspark_draft_ns = monotonicNs() -| td0;
                        if (draft_len > 0) draft_source = .dflash2;
                    }
                }
                if (draft_len == 0 and want_dspark) {
                    const ds_k = self.dspark.?.recommendedDraftLen(max_k);
                    if (ds_k > 0) {
                        const td0 = monotonicNs();
                        if (comptime @hasDecl(DSparkSession, "draftBlockFixedWithIngest")) {
                            const pm = self.pending_dspark_m;
                            const psp = self.pending_dspark_start_pos;
                            self.clearPendingDsparkIngest();
                            draft_len = try self.dspark.?.draftBlockFixedWithIngest(
                                next_tok,
                                draft_buf[0..ds_k],
                                &self.taps_buf.?,
                                self.scratch_chunk_cap,
                                pm,
                                psp,
                            );
                        } else {
                            try self.flushPendingDsparkIngestStandalone();
                            draft_len = try self.dspark.?.draftBlockFixed(next_tok, draft_buf[0..ds_k]);
                        }
                        dspark_draft_ns = monotonicNs() -| td0;
                        if (draft_len > 0) draft_source = .dspark;
                    }
                }
            }

            if (draft_len == 0) {
                // Standard 1-token decode step (uses reusable decode CB + deferred drafter tap ingest!)
                const start_pos_plain = self.pos;
                const t_plain0 = monotonicNs();
                const single = [1]u32{next_tok};
                const defer_tap = want_neural and (want_dflash2 or comptime @hasDecl(DSparkSession, "draftBlockFixedWithIngest"));
                try self.runForwardChunkInternal(
                    &single,
                    null,
                    1,
                    unembed_mode,
                    false,
                    want_neural,
                    want_neural and !defer_tap,
                );
                const plain_ns = monotonicNs() -| t_plain0;
                if (defer_tap) {
                    self.setSlotPendingDspark(0, 0, 1, start_pos_plain);
                }
                if (want_dflash2 and can_spec and !self.last_forward_recorded_cold_cb) {
                    self.dflash2.?.recordPlainStepNs(plain_ns);
                } else if (want_dspark and can_spec and !self.last_forward_recorded_cold_cb) {
                    self.dspark.?.recordPlainStepNs(plain_ns);
                }
                next_tok = if (fast_greedy)
                    try self.readGpuArgmax(0)
                else blk: {
                    const lrow = try self.logitsSliceMut(0);
                    suppressForbiddenLogitsRow(lrow);
                    break :blk try samp.sampleFullWithScratch(self.allocator, lrow, &penalties, null, &self.samp_scratch);
                };
                continue;
            }

            // Speculative batch verification: `[next_tok, draft_buf[0..draft_len]]` (`m = 1 + draft_len`)
            var verify_toks: [MAX_VERIFY_TOKENS]u32 = undefined;
            verify_toks[0] = next_tok;
            @memcpy(verify_toks[1 .. 1 + draft_len], draft_buf[0..draft_len]);
            const m = 1 + draft_len;

            const start_pos = self.pos;
            const gpu_top_k: usize = if (can_spec_stochastic)
                (if (opts.sampling.top_k) |tk| @min(tk, MAX_TOPK) else MAX_TOPK)
            else
                0;
            const verify_unembed: UnembedMode = if (fast_greedy)
                .greedy_argmax
            else
                .{ .topk_sumexp = .{
                    .top_k = @intCast(gpu_top_k),
                    .inv_temp = 1.0 / opts.sampling.temperature,
                } };

            const tv0 = monotonicNs();
            try self.runForwardChunkInternal(
                verify_toks[0..m],
                null,
                m,
                verify_unembed,
                true,
                want_neural,
                false,
            );
            const verify_ns = monotonicNs() -| tv0;

            // Exact lossless verification: O(K) GPU-argmax (greedy) or GPU Top-K + full-vocab sum_exp (stochastic)
            const outcome = if (fast_greedy) blk: {
                const argmax_ids = (try self.argmax_ids_buf.asSliceConst(u32))[0..m];
                const argmax_flags = (try self.argmax_flags_buf.asSliceConst(u32))[0..m];
                break :blk try verifyGreedyFromArgmax(draft_buf[0..draft_len], argmax_ids, argmax_flags);
            } else blk: {
                const topk_ids = (try self.topk_ids_buf.asSliceMut(u32))[0 .. m * gpu_top_k];
                const topk_vals = (try self.topk_vals_buf.asSliceMut(f32))[0 .. m * gpu_top_k];
                const topk_flags = (try self.topk_flags_buf.asSliceConst(u32))[0..m];
                const topk_sum_exp = (try self.topk_sum_exp_buf.asSliceMut(f32))[0..m];
                const all_logits = (try self.logits_buf.asSliceMut(f32))[0 .. m * self.cfg.unpadded_vocab_size];
                suppressForbiddenTopkSumExpRows(
                    all_logits,
                    topk_ids,
                    topk_vals,
                    topk_sum_exp,
                    gpu_top_k,
                    self.cfg.unpadded_vocab_size,
                    m,
                    1.0 / opts.sampling.temperature,
                );
                const sd_opt: ?[]const generation.speculative.SparseDraftDist = if (has_sparse_dists)
                    sparse_dists_buf[0..draft_len]
                else
                    null;
                break :blk try generation.speculative.verifySparseStochasticFromTopKWithSumExpScratch(
                    self.allocator,
                    draft_buf[0..draft_len],
                    sd_opt,
                    topk_ids,
                    topk_vals,
                    topk_flags,
                    topk_sum_exp,
                    gpu_top_k,
                    all_logits,
                    self.cfg.unpadded_vocab_size,
                    opts.sampling,
                    &self.sparse_verify_scratch,
                    &samp.rng,
                );
            };

            // Check if any accepted token hits stop (respecting `ignore_eos` and `min_tokens`)
            var accepted: usize = outcome.accepted_count;
            var bonus_tok: u32 = outcome.next_token;
            var hit_stop = false;
            for (0..outcome.accepted_count) |ai| {
                const tok = draft_buf[ai];
                if (self.shouldStop(tok, opts, stats.generated_tokens + ai)) {
                    accepted = ai + 1;
                    bonus_tok = tok;
                    hit_stop = true;
                    break;
                }
            }

            // Zero-dispatch exact GPU rollback of KV position & ShortConv states to `start_pos + 1 + accepted`
            const kept_count = 1 + accepted;
            if (kept_count < m) {
                self.setSlotConvRollback(0, self.last_snap_base[0] + @as(i32, @intCast(kept_count - 1)));
                self.pos = start_pos + kept_count;
            }
            if (want_neural) {
                if (want_dflash2 or comptime @hasDecl(DSparkSession, "draftBlockFixedWithIngest")) {
                    self.setSlotPendingDspark(0, 0, kept_count, start_pos);
                } else {
                    try self.dspark.?.ingestTaps(&self.taps_buf.?, self.scratch_chunk_cap, kept_count, start_pos);
                }
            }

            // Record stats & update adaptive controllers
            stats.spec_steps += 1;
            stats.spec_proposed += draft_len;
            stats.spec_accepted += accepted;
            switch (draft_source) {
                .dflash2 => {
                    stats.dflash2_proposed += draft_len;
                    stats.dflash2_accepted += accepted;
                    const rec_draft_ns: u64 = dspark_draft_ns;
                    const rec_verify_ns: u64 = if (!self.last_forward_recorded_cold_cb) verify_ns else 0;
                    self.dflash2.?.recordOutcome(draft_len, accepted, rec_draft_ns, rec_verify_ns);
                },
                .dspark => {
                    stats.dspark_proposed += draft_len;
                    stats.dspark_accepted += accepted;
                    const rec_draft_ns: u64 = dspark_draft_ns;
                    const rec_verify_ns: u64 = if (!self.last_forward_recorded_cold_cb) verify_ns else 0;
                    self.dspark.?.recordOutcome(draft_len, accepted, rec_draft_ns, rec_verify_ns);
                },
                .suffix => {
                    stats.suffix_proposed += draft_len;
                    stats.suffix_accepted += accepted;
                    self.suffix.recordOutcome(draft_len, accepted);
                },
                .none => {},
            }

            // Emit all accepted draft tokens
            var stop_now = false;
            for (0..accepted) |ai| {
                const tok = draft_buf[ai];
                if (self.shouldStop(tok, opts, stats.generated_tokens)) {
                    stop_now = true;
                    break;
                }
                if (stats.generated_tokens >= opts.max_new_tokens) {
                    stop_now = true;
                    break;
                }
                try out_tokens.append(self.allocator, tok);
                stats.generated_tokens += 1;
                try self.suffix.appendToken(tok);
                if (on_token) |cb| {
                    if (!cb(on_token_ctx, tok)) {
                        stop_now = true;
                        break;
                    }
                }
            }
            if (stop_now or hit_stop) break;

            next_tok = bonus_tok;
        }

        // Update cached token sequence & save end-of-turn prefix checkpoint for instant multi-turn chat reuse!
        const allow_save_ckpt = opts.use_prefix_cache and (!self.cached_had_images or self.cached_image_hash != 0) and
            self.pos <= self.max_seq;
        if (allow_save_ckpt) {
            const total_seq = prompt_tokens.len + out_tokens.items.len;
            if (total_seq <= self.max_seq and self.pos >= prompt_tokens.len) {
                const avail_gen = @min(out_tokens.items.len, self.pos - prompt_tokens.len);
                if (avail_gen > 0) {
                    @memcpy(self.cached_tokens[prompt_tokens.len .. prompt_tokens.len + avail_gen], out_tokens.items[0..avail_gen]);
                }
                self.cached_len = prompt_tokens.len + avail_gen;
                if (want_dflash2 and self.dflash2 != null) {
                    self.cached_dspark_len = @min(self.dflash2LogicalCtxLen(), self.cached_len);
                } else if (want_dspark and self.dspark != null) {
                    self.cached_dspark_len = @min(self.dsparkLogicalCtxLen(), self.cached_len);
                }
                if (self.cached_len > prompt_tokens.len) {
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    _ = try self.encodeFlushPendingDsparkIngest(&enc);
                    self.encodeFlushPendingConvRollback(&enc);
                    try self.encodeSavePrefixCheckpoint(&enc, self.cached_len, null, false);
                    enc.end();
                    _ = try cmd.commitAndWait(null, "prefix_ckpt");
                }
            }
        }

        stats.decode_ns = monotonicNs() -| t_dec0;
        return stats;
    }

    /// Materializes a deferred speculative ShortConv rollback into `slot`'s live `sconv_buf` via
    /// GPU private->private blits so transitions to `stepBatch` or end-of-turn prefix checkpoints
    /// always observe exact rolled-back ShortConv states.
    fn encodeFlushPendingConvRollbackForSlot(self: *Inkling2Session, enc: *metal.ComputeEncoder, slot: usize) void {
        if (slot >= self.sconv_snap_slots_cap) return;
        const rb = self.getSlotConvRollback(slot);
        if (rb < 0) return;
        const snap_idx: u64 = @intCast(rb);
        const sc_base: u64 = @as(u64, slot) * self.sconv_slot_bytes;
        const snap_base: u64 = @as(u64, slot) * self.sconv_snap_slot_bytes;
        const kv_bytes: u64 = @intCast(3 * self.cfg.kvDim() * 4);
        const h_bytes: u64 = @intCast(3 * self.cfg.hidden_size * 4);
        enc.blitBarrier();
        for (self.visits) |vc| {
            enc.copyBuffer(&self.sconv_snap_buf, snap_base + vc.k_sconv_snap_off + snap_idx * kv_bytes, &self.sconv_buf, sc_base + vc.k_sconv_off, kv_bytes);
            enc.copyBuffer(&self.sconv_snap_buf, snap_base + vc.v_sconv_snap_off + snap_idx * kv_bytes, &self.sconv_buf, sc_base + vc.v_sconv_off, kv_bytes);
            enc.copyBuffer(&self.sconv_snap_buf, snap_base + vc.attn_sconv_snap_off + snap_idx * h_bytes, &self.sconv_buf, sc_base + vc.attn_sconv_off, h_bytes);
            enc.copyBuffer(&self.sconv_snap_buf, snap_base + vc.mlp_sconv_snap_off + snap_idx * h_bytes, &self.sconv_buf, sc_base + vc.mlp_sconv_off, h_bytes);
        }
        enc.blitBarrier();
        self.setSlotConvRollback(slot, -1);
    }

    fn encodeFlushPendingConvRollback(self: *Inkling2Session, enc: *metal.ComputeEncoder) void {
        self.encodeFlushPendingConvRollbackForSlot(enc, 0);
    }

    // ========================================================================
    // Wave 3 Continuous-Batching Multi-Slot Decode API (`B_max = 8`)
    // ========================================================================

    pub fn acquireBatchSlot(self: *Inkling2Session) ?session_module.BatchSlotId {
        for (self.batch_slots, 0..) |st, i| {
            if (!st.in_use) {
                self.batch_slots[i] = .{ .in_use = true, .sconv_needs_zero = true };
                return @intCast(i);
            }
        }
        return null;
    }

    fn canGrowSlotForPrefixPreservation(self: *const Inkling2Session) bool {
        if (self.batch_slots_cap >= 3 or self.prefix_ckpt_max_slots == 0) return false;
        if (self.device.info.recommended_max_working_set_size < 24 * 1024 * 1024 * 1024) return false;
        if (self.prefix_cache_budget_bytes) |budget| {
            if (self.kv_slot_bytes * @as(u64, self.batch_slots_cap) > budget) return false;
        }
        return true;
    }

    /// Acquires a batch slot with prefix-cache awareness:
    /// - Reuses an idle slot in-place when `prompt_tokens` continues its cached conversation.
    /// - Routes forked side-branches (e.g. `title-fork`, matching an earlier checkpoint strictly
    ///   before a cached conversation's tip) and disjoint short probes (e.g. fallback `title`)
    ///   to an alternate slot so the hot main conversation's KV + ShortConv + DFlash2 cache stays intact!
    pub fn acquireBatchSlotForPrompt(
        self: *Inkling2Session,
        prompt_tokens: []const u32,
        has_images: bool,
        image_hash: u64,
    ) ?session_module.BatchSlotId {
        var best_match_slot: ?usize = null;
        var best_match_pos: usize = 0;

        for (0..self.batch_slots_cap) |s| {
            if (self.batch_slots[s].in_use) continue;
            if (self.findBestPrefixCheckpointForSlot(s, prompt_tokens, false, has_images, image_hash)) |ckpt| {
                if (best_match_slot == null or ckpt.pos > best_match_pos) {
                    best_match_slot = s;
                    best_match_pos = ckpt.pos;
                }
            }
        }

        if (best_match_slot) |ms| {
            const owner_len = self.slotCachedLen(ms);
            const is_fork = (owner_len >= 1024 and best_match_pos + 24 < owner_len);
            if (is_fork) {
                var alt: ?usize = null;
                var alt_len: usize = std.math.maxInt(usize);
                var alt_tick: u64 = std.math.maxInt(u64);
                for (0..self.batch_slots_cap) |s| {
                    if (s == ms or self.batch_slots[s].in_use) continue;
                    const clen = self.slotCachedLen(s);
                    if (clen >= owner_len) continue;
                    const tick = self.slot_last_used_tick[s];
                    if (alt == null or clen < alt_len or (clen == alt_len and tick < alt_tick)) {
                        alt = s;
                        alt_len = clen;
                        alt_tick = tick;
                    }
                }
                if (alt == null and self.canGrowSlotForPrefixPreservation()) {
                    const grow_idx = self.batch_slots_cap;
                    if (grow_idx < session_module.MAX_BATCH_SLOTS and !self.batch_slots[grow_idx].in_use) {
                        alt = grow_idx;
                    }
                }
                if (alt) |a| {
                    self.batch_slots[a] = .{ .in_use = true, .sconv_needs_zero = true };
                    return @intCast(a);
                }
            }
            self.batch_slots[ms] = .{ .in_use = true, .sconv_needs_zero = true };
            return @intCast(ms);
        }

        // Disjoint prompt: pick an empty idle slot first, else lazily grow 1->2 to protect a hot
        // long-context slot, else evict the idle slot with the smallest cached prefix (LRU tie-break).
        var empty_slot: ?usize = null;
        var victim_slot: ?usize = null;
        var victim_len: usize = std.math.maxInt(usize);
        var victim_tick: u64 = std.math.maxInt(u64);
        var max_idle_cached: usize = 0;
        var has_idle_multimodal: bool = false;

        for (0..self.batch_slots_cap) |s| {
            if (self.batch_slots[s].in_use) continue;
            const clen = self.slotCachedLen(s);
            if (clen > max_idle_cached) max_idle_cached = clen;
            if (self.slotCachedHadImages(s) and clen >= 64) has_idle_multimodal = true;
            if (clen == 0) {
                if (empty_slot == null) empty_slot = s;
                continue;
            }
            const tick = self.slot_last_used_tick[s];
            if (victim_slot == null or clen < victim_len or (clen == victim_len and tick < victim_tick)) {
                victim_slot = s;
                victim_len = clen;
                victim_tick = tick;
            }
        }
        if (empty_slot) |es| {
            self.batch_slots[es] = .{ .in_use = true, .sconv_needs_zero = true };
            return @intCast(es);
        }
        if ((max_idle_cached >= 1024 or has_idle_multimodal) and self.canGrowSlotForPrefixPreservation()) {
            const grow_idx = self.batch_slots_cap;
            if (grow_idx < session_module.MAX_BATCH_SLOTS and !self.batch_slots[grow_idx].in_use) {
                self.batch_slots[grow_idx] = .{ .in_use = true, .sconv_needs_zero = true };
                return @intCast(grow_idx);
            }
        }
        if (victim_slot) |vs| {
            self.batch_slots[vs] = .{ .in_use = true, .sconv_needs_zero = true };
            return @intCast(vs);
        }

        // All currently allocated slots are in use -> grow into next unused slot.
        return self.acquireBatchSlot();
    }

    pub fn releaseBatchSlot(self: *Inkling2Session, slot: session_module.BatchSlotId) void {
        if (slot >= session_module.MAX_BATCH_SLOTS) return;
        const st = &self.batch_slots[slot];
        if (!st.in_use) return;

        // Save end-of-turn prefix checkpoint for ANY slot so multi-turn conversations running on
        // slot 0 OR peer slots (e.g. concurrent with `title-fork`) retain full prefix cache continuity!
        const keep_prefix = st.opts.use_prefix_cache and
            (!self.slotCachedHadImages(slot) or self.slotCachedImageHash(slot) != 0) and
            st.pos <= self.max_seq;
        if (keep_prefix) {
            const ckpt_pos = @min(self.slotCachedLen(slot), st.pos);
            self.clampSlotCachedLen(slot, ckpt_pos);
            const has_pending_ing = (self.getSlotPendingDspark(slot).m > 0);
            const has_pending_rb = (self.getSlotConvRollback(slot) >= 0);
            if (ckpt_pos > st.prompt_len or has_pending_ing or has_pending_rb) {
                if (self.device.beginCommandBuffer()) |cb_val| {
                    var cmd = cb_val;
                    defer cmd.deinit();
                    if (cmd.beginComputeEncoderConcurrent()) |enc_val| {
                        var enc = enc_val;
                        _ = self.encodeFlushPendingDsparkIngestForSlot(&enc, slot) catch {};
                        self.encodeFlushPendingConvRollbackForSlot(&enc, slot);
                        if (ckpt_pos > st.prompt_len) {
                            self.encodeSavePrefixCheckpointForSlotWithProtected(&enc, slot, ckpt_pos, null, false, null) catch {};
                        }
                        enc.end();
                        _ = cmd.commitAndWait(null, "prefix_ckpt") catch {};
                    } else |_| {}
                } else |_| {}
            }
            if (slot < dflash2_mod.MAX_DFLASH2_SLOTS and self.dflash2 != null and st.want_dflash2) {
                self.setSlotCachedDsparkLen(slot, @min(self.slotDflash2LogicalCtxLen(slot), self.slotCachedLen(slot)));
            }
            self.touchSlotTick(slot);
        } else if (slot > 0 and slot < MAX_SPEC_BATCH_SLOTS) {
            if (slot < dflash2_mod.MAX_DFLASH2_SLOTS) {
                if (self.dflash2) |*df| df.resetSlot(slot);
            }
        }

        if (slot > 0 and slot < MAX_SPEC_BATCH_SLOTS) {
            if (slot < dspark_mod.MAX_DSPARK_SLOTS) {
                if (self.dspark) |*d| {
                    if (comptime @hasDecl(DSparkSession, "resetSlot")) {
                        d.resetSlot(slot);
                    }
                }
            }
            self.slot_suffix[slot - 1].resetAll();
        }
        self.clearSlotPendingDspark(slot);
        self.setSlotConvRollback(slot, -1);

        st.penalties.deinit(self.allocator);
        st.* = .{};
    }

    fn shouldStopSlotWithCount(self: *const Inkling2Session, tok: u32, st: *const BatchSlotState, generated_so_far: usize) bool {
        if (generated_so_far < st.opts.min_tokens) return false;
        if (!st.opts.ignore_eos and self.cfg.isStopToken(tok)) return true;
        for (st.stop_tokens_copy[0..st.stop_tokens_len]) |s| {
            if (tok == s) return true;
        }
        return false;
    }

    fn shouldStopSlot(self: *const Inkling2Session, tok: u32, st: *const BatchSlotState) bool {
        return self.shouldStopSlotWithCount(tok, st, st.generated_tokens);
    }

    /// Prefills `prompt_tokens` into `slot` (`0..MAX_BATCH_SLOTS-1`) and samples its first token.
    /// Slot 0 reuses the hybrid KV+ShortConv prefix cache & DSpark/Suffix state; slots 1..7 lazily
    /// upgrade the multi-slot KV+ShortConv pool on first use.
    pub fn prefillSlot(
        self: *Inkling2Session,
        slot: session_module.BatchSlotId,
        prompt_tokens: []const u32,
        image_embeds: ?[]const f32,
        opts: GenerateOptions,
    ) !session_module.BatchPrefillResult {
        if (slot >= session_module.MAX_BATCH_SLOTS) return error.InvalidConfig;
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (prompt_tokens.len > self.max_seq) return error.ContextLengthExceeded;
        if (slot >= self.batch_slots_cap) {
            try self.ensureBatchPool(@as(usize, slot) + 1);
        }

        const has_multi_slot_dspark = comptime @hasDecl(DSparkSession, "draftBatchSlots");
        const can_slot_dflash2 = (self.dflash2 != null and self.taps_buf != null) and
            ((slot == 0) or (slot < dflash2_mod.MAX_DFLASH2_SLOTS and self.dflash2.?.supportsBatchedSlots()));
        const want_slot_dflash2 = can_slot_dflash2 and (opts.draft_mode == .dflash2 or opts.draft_mode == .auto);
        const can_slot_dspark = (slot == 0) or (has_multi_slot_dspark and slot < dspark_mod.MAX_DSPARK_SLOTS);
        self.clearSlotPendingDspark(slot);
        self.setSlotConvRollback(slot, -1);
        if (slot < MAX_SPEC_BATCH_SLOTS) {
            self.sconv_snap_parity[slot] = 0;
            self.last_snap_base[slot] = 0;
        }

        const st = &self.batch_slots[slot];
        st.penalties.deinit(self.allocator);
        st.* = .{
            .in_use = true,
            .pos = 0,
            .generated_tokens = 0,
            .next_tok = 0,
            .sconv_needs_zero = true,
            .opts = opts,
            .prompt_len = prompt_tokens.len,
            .want_dflash2 = want_slot_dflash2,
            .want_dspark = !want_slot_dflash2 and can_slot_dspark and (opts.draft_mode == .dspark or opts.draft_mode == .auto) and self.dspark != null and self.taps_buf != null,
            .finished = false,
        };
        const stop_n = @min(opts.stop_tokens.len, st.stop_tokens_copy.len);
        @memcpy(st.stop_tokens_copy[0..stop_n], opts.stop_tokens[0..stop_n]);
        st.stop_tokens_len = stop_n;
        st.opts.stop_tokens = st.stop_tokens_copy[0..stop_n];
        st.sampler = try generation.Sampler.init(opts.sampling);
        if (opts.sampling.hasPenalties()) {
            try st.penalties.recordPromptTokens(self.allocator, prompt_tokens);
        }

        const fast_greedy = (opts.sampling.mode == .greedy and !opts.sampling.hasPenalties());
        const unembed_mode: UnembedMode = if (fast_greedy) .greedy_argmax else .logits;

        const t0 = monotonicNs();
        var cached_toks: usize = 0;

        const H_dim = self.cfg.hidden_size;
        const slot0_has_images = if (image_embeds) |ie| (ie.len / H_dim) > 0 else false;
        const slot0_better_peer: ?PrefixCheckpoint = if (slot == 0 and opts.use_prefix_cache and self.batch_slots_cap > 1) blk: {
            const best_any = self.findBestPrefixCheckpointAcrossSlots(prompt_tokens, false, slot0_has_images, opts.image_hash, 0);
            if (best_any) |cand| {
                if (cand.owner_slot != 0) break :blk cand;
            }
            break :blk null;
        } else null;

        if (slot == 0 and slot0_better_peer == null) {
            cached_toks = try self.prefillInternal(
                prompt_tokens,
                image_embeds,
                st.want_dflash2,
                st.want_dspark,
                unembed_mode,
                opts.use_prefix_cache,
                opts.image_hash,
                opts.max_new_tokens,
            );
            if (st.want_dflash2 and self.dflash2 != null) self.dflash2.?.setSamplingMode(!fast_greedy);
            if (st.want_dspark and self.dspark != null) self.dspark.?.setSamplingMode(!fast_greedy);
            st.pos = self.pos;
            st.sconv_needs_zero = false;
            self.touchSlotTick(0);
        } else {
            const H = self.cfg.hidden_size;
            const num_img_toks: usize = if (image_embeds) |ie| ie.len / H else 0;
            const has_images = (num_img_toks > 0);
            const kv_target = @min(self.max_seq, prompt_tokens.len + @min(opts.max_new_tokens, 512));

            // Multi-slot hybrid prefix cache: matches the deepest intact checkpoint across ALL slots
            // (in-place zero-copy continuation when `ckpt.owner_slot == slot`, or ~2 ms GPU `copyBuffer`
            // clone from `src_slot = ckpt.owner_slot` when branching/promoting across slots!).
            var restore_ckpt: ?PrefixCheckpoint = null;
            if (opts.use_prefix_cache and self.prefix_ckpt_max_slots > 0) {
                if (self.findBestPrefixCheckpointAcrossSlots(prompt_tokens, false, has_images, opts.image_hash, slot)) |ckpt| {
                    const src_slot: usize = ckpt.owner_slot;
                    const src_live_max = @max(
                        self.slotMaxWrittenPos(src_slot),
                        if (self.batch_slots[src_slot].in_use) self.batch_slots[src_slot].pos else 0,
                    );
                    const sliding_ok = !(src_live_max > self.sliding_cap and src_live_max > ckpt.pos and (src_live_max - ckpt.pos) > self.sliding_slack);
                    if (sliding_ok) {
                        restore_ckpt = ckpt;
                    }
                }
            }

            const start_offset: usize = if (restore_ckpt) |ckpt| ckpt.pos else 0;
            const rem_tokens = prompt_tokens[start_offset..];
            cached_toks = start_offset;
            const same_owner = if (restore_ckpt) |ckpt| (ckpt.owner_slot == slot) else false;
            const protected_slot: ?usize = if (restore_ckpt) |ckpt| ckpt.slot else null;

            var clone_slot_dflash2 = false;
            var reuse_inplace_dflash2 = false;
            var capture_slot_dflash2 = st.want_dflash2 and self.dflash2 != null;
            var capture_slot_dspark = !capture_slot_dflash2 and st.want_dspark and comptime @hasDecl(DSparkSession, "encodeIngestTapsForSlot");
            if (restore_ckpt) |ckpt| {
                const src_slot: usize = ckpt.owner_slot;
                const src_live_max = @max(
                    self.slotMaxWrittenPos(src_slot),
                    if (self.batch_slots[src_slot].in_use) self.batch_slots[src_slot].pos else 0,
                );
                if (capture_slot_dflash2 and ckpt.pos <= self.slotCachedDsparkLen(src_slot) and
                    self.dflash2.?.canCloneSlotPrefix(src_slot, ckpt.pos, self.slotDflash2LogicalCtxLen(src_slot), src_live_max))
                {
                    if (src_slot == slot) {
                        reuse_inplace_dflash2 = true;
                    } else {
                        clone_slot_dflash2 = true;
                    }
                } else {
                    capture_slot_dflash2 = false;
                    st.want_dflash2 = false;
                }
                capture_slot_dspark = false;
                st.want_dspark = false;
            }
            const capture_slot_taps = capture_slot_dflash2 or capture_slot_dspark;

            if (capture_slot_dflash2) {
                try self.dflash2.?.ensureSlot(slot);
                if (reuse_inplace_dflash2) {
                    self.dflash2.?.rollbackSlotTo(slot, start_offset);
                } else {
                    self.dflash2.?.resetSlot(slot);
                }
                self.dflash2.?.setSamplingModeForSlot(slot, !fast_greedy);
                try self.dflash2.?.ensureKvCap(kv_target);
            } else if (capture_slot_dspark) {
                if (comptime @hasDecl(DSparkSession, "ensureSlot")) {
                    try self.dspark.?.ensureSlot(slot);
                    self.dspark.?.resetSlot(slot);
                }
                try self.dspark.?.ensureKvCap(kv_target);
            } else if (self.dflash2 != null and slot < dflash2_mod.MAX_DFLASH2_SLOTS and !same_owner) {
                self.dflash2.?.resetSlot(slot);
            }
            try self.ensureKvCap(kv_target);

            if (same_owner) {
                self.invalidateSlotCheckpointsAbove(slot, start_offset);
                self.clampSlotCachedLen(slot, start_offset);
            } else {
                self.invalidateSlotPrefixCache(slot);
            }

            if (restore_ckpt) |ckpt| {
                st.sconv_needs_zero = false;
                const src_slot: usize = ckpt.owner_slot;
                // Exact 0-rem prefix hit: restore ShortConv (+ KV/DFlash2 clone if cross-slot) and run 1-token unembed!
                if (rem_tokens.len == 0) {
                    const fh_off: u64 = @as(u64, ckpt.slot) * @as(u64, H) * 4;
                    const S = self.scratch;
                    const sb = &self.scratch_buf;
                    var cmd = try self.device.beginCommandBuffer();
                    defer cmd.deinit();
                    var enc = try cmd.beginComputeEncoderConcurrent();
                    if (clone_slot_dflash2 or reuse_inplace_dflash2) {
                        if (try self.encodeFlushAllPendingDsparkIngests(&enc)) {
                            enc.memoryBarrier();
                        }
                    }
                    if (src_slot != slot) {
                        enc.copyBuffer(&self.kv_cache_buf, @as(u64, src_slot) * self.kv_slot_bytes, &self.kv_cache_buf, @as(u64, slot) * self.kv_slot_bytes, self.kv_slot_bytes);
                    }
                    enc.copyBuffer(&self.prefix_sconv_pool.?, @as(u64, ckpt.slot) * self.sconv_slot_bytes, &self.sconv_buf, @as(u64, slot) * self.sconv_slot_bytes, self.sconv_slot_bytes);
                    if (clone_slot_dflash2) {
                        self.dflash2.?.encodeCloneSlotPrefix(&enc, src_slot, slot, ckpt.pos);
                    }
                    enc.blitBarrier();
                    if (self.weights.hint8 != null) {
                        self.encodeUnembedHint8FromBuf(&enc, &self.prefix_final_h_pool.?, fh_off, 1, unembed_mode);
                    } else switch (unembed_mode) {
                        .none => {},
                        .greedy_argmax => {
                            self.kernels.encodeUnembedArgmax(
                                &enc,
                                &self.prefix_final_h_pool.?,
                                fh_off,
                                &self.weights.trunk_buf,
                                self.weights.unembed_off,
                                sb,
                                S.unembed_partial_vals,
                                sb,
                                S.unembed_partial_ids,
                                sb,
                                S.unembed_partial_flags,
                                &self.argmax_ids_buf,
                                0,
                                &self.argmax_vals_buf,
                                0,
                                &self.argmax_flags_buf,
                                0,
                                1,
                                @intCast(self.cfg.unpadded_vocab_size),
                                @intCast(H),
                                0,
                            );
                        },
                        .logits => {
                            try self.kernels.encodeLinear(
                                &enc,
                                &self.prefix_final_h_pool.?,
                                fh_off,
                                &self.weights.trunk_buf,
                                self.weights.unembed_off,
                                null,
                                0,
                                null,
                                0,
                                &self.logits_buf,
                                0,
                                1,
                                @intCast(self.cfg.unpadded_vocab_size),
                                @intCast(H),
                                self.cfg.final_logit_softcapping,
                            );
                        },
                        .topk_sumexp => |tk| {
                            try self.kernels.encodeLinear(
                                &enc,
                                &self.prefix_final_h_pool.?,
                                fh_off,
                                &self.weights.trunk_buf,
                                self.weights.unembed_off,
                                null,
                                0,
                                null,
                                0,
                                &self.logits_buf,
                                0,
                                1,
                                @intCast(self.cfg.unpadded_vocab_size),
                                @intCast(H),
                                self.cfg.final_logit_softcapping,
                            );
                            enc.memoryBarrier();
                            self.kernels.encodeTopkSumexpRows(
                                &enc,
                                &self.logits_buf,
                                0,
                                &self.topk_ids_buf,
                                0,
                                &self.topk_vals_buf,
                                0,
                                &self.topk_flags_buf,
                                0,
                                &self.topk_sum_exp_buf,
                                0,
                                1,
                                @intCast(self.cfg.unpadded_vocab_size),
                                tk.top_k,
                                tk.inv_temp,
                            );
                        },
                    }
                    enc.end();
                    _ = try cmd.commitAndWait(null, "inkling2_slot_prefill_exact_hit");
                    st.pos = prompt_tokens.len;
                    if (slot == 0) {
                        self.pos = st.pos;
                        self.sconv_needs_zero = false;
                    }
                    self.setSlotMaxWrittenPos(slot, st.pos);
                    if (opts.use_prefix_cache and (!has_images or opts.image_hash != 0)) {
                        const ds_len: usize = if (clone_slot_dflash2 or reuse_inplace_dflash2) prompt_tokens.len else 0;
                        try self.setSlotCachedState(slot, prompt_tokens, ds_len, has_images, opts.image_hash);
                    }
                    if (self.slotSuffix(slot)) |suf| {
                        suf.resetAll();
                        try suf.appendTokens(prompt_tokens);
                    }
                }
            }

            if (rem_tokens.len > 0) {
                const save_slot_ckpts = opts.use_prefix_cache and self.prefix_ckpt_max_slots > 0 and (!has_images or opts.image_hash != 0);
                const use_slot_inpass_ckpts = save_slot_ckpts and self.hasInPassSconvCkptsForPrefill();
                if (use_slot_inpass_ckpts) try self.ensurePrefixPools();
                var prefill_scratch = try self.acquirePrefillScratch(@min(rem_tokens.len, self.max_chunk_cap));
                defer prefill_scratch.release(self);
                const chunk_cap = self.scratch_chunk_cap;
                const tok_dst = try self.tok_ids_buf.asSliceMut(u32);
                @memcpy(tok_dst[0..rem_tokens.len], rem_tokens);

                var img_cursor: usize = 0;
                var rem_has_img = false;
                if (has_images) {
                    for (prompt_tokens[0..start_offset]) |t| {
                        if (t == self.cfg.image_token_id and img_cursor < num_img_toks) img_cursor += 1;
                    }
                    for (rem_tokens) |t| {
                        if (t == self.cfg.image_token_id) {
                            rem_has_img = true;
                            break;
                        }
                    }
                }

                if (!rem_has_img) {
                    const pos_dst = try self.pos_buf.asSliceMut(u32);
                    var offset: usize = 0;
                    while (offset < rem_tokens.len) {
                        const batch_start = offset;
                        var n_chunks: usize = 0;
                        var scan = offset;
                        while (scan < rem_tokens.len and n_chunks < MAX_PREFILL_POS_SLOTS) {
                            const eff_cap = self.effectiveChunkCapForPos(start_offset + scan, chunk_cap);
                            const clen = @min(eff_cap, rem_tokens.len - scan);
                            pos_dst[n_chunks] = @intCast(start_offset + scan);
                            n_chunks += 1;
                            scan += clen;
                        }
                        var cmd = try self.device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        if (batch_start == 0) {
                            if (capture_slot_taps or clone_slot_dflash2 or reuse_inplace_dflash2) {
                                if (try self.encodeFlushAllPendingDsparkIngests(&enc)) {
                                    enc.memoryBarrier();
                                }
                            }
                            if (restore_ckpt) |ckpt| {
                                const src_slot: usize = ckpt.owner_slot;
                                if (src_slot != slot) {
                                    enc.copyBuffer(&self.kv_cache_buf, @as(u64, src_slot) * self.kv_slot_bytes, &self.kv_cache_buf, @as(u64, slot) * self.kv_slot_bytes, self.kv_slot_bytes);
                                }
                                enc.copyBuffer(&self.prefix_sconv_pool.?, @as(u64, ckpt.slot) * self.sconv_slot_bytes, &self.sconv_buf, @as(u64, slot) * self.sconv_slot_bytes, self.sconv_slot_bytes);
                                if (clone_slot_dflash2) {
                                    self.dflash2.?.encodeCloneSlotPrefix(&enc, src_slot, slot, ckpt.pos);
                                }
                                enc.blitBarrier();
                            }
                        }
                        var ci: usize = 0;
                        while (ci < n_chunks) : (ci += 1) {
                            const abs_pos = start_offset + offset;
                            const eff_cap = self.effectiveChunkCapForPos(abs_pos, chunk_cap);
                            const chunk_len = @min(eff_cap, rem_tokens.len - offset);
                            const is_last = (offset + chunk_len == rem_tokens.len);

                            var ckpt_plan = InPassCkptPlan{};
                            if (use_slot_inpass_ckpts and self.hasInPassSconvCkptsForM(chunk_len)) {
                                const n_ck = planInPassCheckpoints(abs_pos, chunk_len, prompt_tokens.len, is_last, &ckpt_plan.tok_counts);
                                ckpt_plan.num_ckpts = n_ck;
                                for (0..n_ck) |k| {
                                    const ck_pos = abs_pos + ckpt_plan.tok_counts[k];
                                    ckpt_plan.slots[k] = @intCast(self.allocPrefixCheckpointSlotForOwner(slot, ck_pos, false, false, protected_slot));
                                }
                            }

                            try self.encodeForwardChunk(
                                &enc,
                                @intCast(offset * 4),
                                @intCast(ci * 4),
                                false,
                                chunk_len,
                                abs_pos,
                                if (is_last) 1 else 0,
                                if (is_last) unembed_mode else .none,
                                false,
                                capture_slot_taps,
                                slot,
                                false,
                                if (ckpt_plan.num_ckpts > 0) &ckpt_plan else null,
                            );
                            if (capture_slot_dflash2) {
                                enc.memoryBarrier();
                                try self.dflash2.?.encodeIngestTapsForSlot(&enc, slot, &self.taps_buf.?, self.scratch_chunk_cap, 0, chunk_len, abs_pos);
                                self.dflash2.?.setSlotCtxLen(slot, abs_pos + chunk_len);
                                if (!is_last) enc.memoryBarrier();
                            } else if (capture_slot_dspark) {
                                if (comptime @hasDecl(DSparkSession, "encodeIngestTapsForSlot")) {
                                    enc.memoryBarrier();
                                    try self.dspark.?.encodeIngestTapsForSlot(&enc, slot, &self.taps_buf.?, self.scratch_chunk_cap, 0, chunk_len, abs_pos);
                                    self.dspark.?.setSlotCtxLen(slot, abs_pos + chunk_len);
                                    if (!is_last) enc.memoryBarrier();
                                }
                            }
                            if (save_slot_ckpts) {
                                const fh_off: ?u64 = if (is_last and unembed_mode != .none)
                                    self.scratch.final_h + @as(u64, chunk_len - 1) * @as(u64, H) * 4
                                else
                                    null;
                                try self.encodeSavePrefixCheckpointForSlotWithProtected(&enc, slot, abs_pos + chunk_len, fh_off, false, protected_slot);
                            }
                            offset += chunk_len;
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "inkling2_slot_prefill");
                    }
                } else {
                    var preloaded_guard = try self.acquirePreloadedEmb(@min(rem_tokens.len, chunk_cap));
                    defer preloaded_guard.release(self);
                    var offset: usize = 0;
                    while (offset < rem_tokens.len) {
                        const abs_pos = start_offset + offset;
                        const eff_cap = self.effectiveChunkCapForPos(abs_pos, chunk_cap);
                        const chunk_len = @min(eff_cap, rem_tokens.len - offset);
                        const chunk = rem_tokens[offset .. offset + chunk_len];
                        const is_last = (offset + chunk_len == rem_tokens.len);
                        var chunk_has_img = false;
                        for (chunk) |t| {
                            if (t == self.cfg.image_token_id) {
                                chunk_has_img = true;
                                break;
                            }
                        }
                        if (chunk_has_img) {
                            const emb_dst = try self.preloaded_emb_buf.asSliceMut(f32);
                            var ci: usize = 0;
                            while (ci < chunk.len and img_cursor < num_img_toks) {
                                if (chunk[ci] != self.cfg.image_token_id) {
                                    ci += 1;
                                    continue;
                                }
                                const run_start = ci;
                                const img_start = img_cursor;
                                while (ci < chunk.len and img_cursor < num_img_toks and chunk[ci] == self.cfg.image_token_id) {
                                    ci += 1;
                                    img_cursor += 1;
                                }
                                const run_n = ci - run_start;
                                @memcpy(
                                    emb_dst[run_start * H ..][0 .. run_n * H],
                                    image_embeds.?[img_start * H ..][0 .. run_n * H],
                                );
                            }
                        }
                        const pos_dst = try self.pos_buf.asSliceMut(u32);
                        pos_dst[0] = @intCast(abs_pos);

                        var ckpt_plan = InPassCkptPlan{};
                        if (use_slot_inpass_ckpts and self.hasInPassSconvCkptsForM(chunk_len)) {
                            const n_ck = planInPassCheckpointsWithImages(abs_pos, chunk, prompt_tokens.len, is_last, self.cfg.image_token_id, has_images, &ckpt_plan.tok_counts);
                            ckpt_plan.num_ckpts = n_ck;
                            for (0..n_ck) |k| {
                                const ck_pos = abs_pos + ckpt_plan.tok_counts[k];
                                ckpt_plan.slots[k] = @intCast(self.allocPrefixCheckpointSlotForOwner(slot, ck_pos, false, false, protected_slot));
                            }
                        }

                        var cmd = try self.device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        if (offset == 0) {
                            if (capture_slot_taps or clone_slot_dflash2 or reuse_inplace_dflash2) {
                                if (try self.encodeFlushAllPendingDsparkIngests(&enc)) {
                                    enc.memoryBarrier();
                                }
                            }
                            if (restore_ckpt) |ckpt| {
                                const src_slot: usize = ckpt.owner_slot;
                                if (src_slot != slot) {
                                    enc.copyBuffer(&self.kv_cache_buf, @as(u64, src_slot) * self.kv_slot_bytes, &self.kv_cache_buf, @as(u64, slot) * self.kv_slot_bytes, self.kv_slot_bytes);
                                }
                                enc.copyBuffer(&self.prefix_sconv_pool.?, @as(u64, ckpt.slot) * self.sconv_slot_bytes, &self.sconv_buf, @as(u64, slot) * self.sconv_slot_bytes, self.sconv_slot_bytes);
                                if (clone_slot_dflash2) {
                                    self.dflash2.?.encodeCloneSlotPrefix(&enc, src_slot, slot, ckpt.pos);
                                }
                                enc.blitBarrier();
                            }
                        }
                        try self.encodeForwardChunk(
                            &enc,
                            @intCast(offset * 4),
                            0,
                            chunk_has_img,
                            chunk_len,
                            abs_pos,
                            if (is_last) 1 else 0,
                            if (is_last) unembed_mode else .none,
                            false,
                            capture_slot_taps,
                            slot,
                            false,
                            if (ckpt_plan.num_ckpts > 0) &ckpt_plan else null,
                        );
                        if (capture_slot_dflash2) {
                            enc.memoryBarrier();
                            try self.dflash2.?.encodeIngestTapsForSlot(&enc, slot, &self.taps_buf.?, self.scratch_chunk_cap, 0, chunk_len, abs_pos);
                            self.dflash2.?.setSlotCtxLen(slot, abs_pos + chunk_len);
                        } else if (capture_slot_dspark) {
                            if (comptime @hasDecl(DSparkSession, "encodeIngestTapsForSlot")) {
                                enc.memoryBarrier();
                                try self.dspark.?.encodeIngestTapsForSlot(&enc, slot, &self.taps_buf.?, self.scratch_chunk_cap, 0, chunk_len, abs_pos);
                                self.dspark.?.setSlotCtxLen(slot, abs_pos + chunk_len);
                            }
                        }
                        if (save_slot_ckpts) {
                            const fh_off: ?u64 = if (is_last and unembed_mode != .none)
                                self.scratch.final_h + @as(u64, chunk_len - 1) * @as(u64, H) * 4
                            else
                                null;
                            try self.encodeSavePrefixCheckpointForSlotWithProtected(&enc, slot, abs_pos + chunk_len, fh_off, false, protected_slot);
                        }
                        enc.end();
                        _ = try cmd.commitAndWait(null, "inkling2_slot_prefill");
                        offset += chunk_len;
                    }
                }
                st.pos = prompt_tokens.len;
                if (slot == 0) {
                    self.pos = st.pos;
                    self.sconv_needs_zero = false;
                }
                self.setSlotMaxWrittenPos(slot, st.pos);
                if (save_slot_ckpts) {
                    try self.setSlotCachedState(slot, prompt_tokens, if (capture_slot_taps) prompt_tokens.len else 0, has_images, opts.image_hash);
                } else {
                    self.touchSlotTick(slot);
                }
                if (self.slotSuffix(slot)) |suf| {
                    suf.resetAll();
                    try suf.appendTokens(prompt_tokens);
                }
            }
        }

        const prefill_ns = monotonicNs() -| t0;

        const first_tok: u32 = if (fast_greedy)
            try self.readGpuArgmax(0)
        else blk: {
            const lrow = try self.logitsSliceMut(0);
            suppressForbiddenLogitsRow(lrow);
            break :blk try st.sampler.?.sampleFullWithScratch(self.allocator, lrow, &st.penalties, null, &self.samp_scratch);
        };

        const finished_eos = self.shouldStopSlot(first_tok, st);
        st.next_tok = first_tok;
        if (!finished_eos and opts.max_new_tokens > 0) {
            st.generated_tokens = 1;
            if (opts.sampling.hasPenalties()) {
                try st.penalties.recordGeneratedToken(self.allocator, first_tok);
            }
            if (self.slotSuffix(slot)) |suf| {
                try suf.appendToken(first_tok);
            }
        } else {
            st.finished = true;
        }

        return .{
            .cached_prompt_tokens = cached_toks,
            .first_token = first_tok,
            .finished_eos = finished_eos,
            .prefill_ns = prefill_ns,
        };
    }

    /// Encodes a single-CB multi-slot batched decode pass (`B = 2..MAX_BATCH_SLOTS`, 1 token per slot)
    /// reading per-slot KV + ShortConv states via Wave-3 slotted kernels while sharing all model weights 1x!
    fn encodeBatchedDecodeStep(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        m: usize,
        max_pos: usize,
        unembed_mode: UnembedMode,
    ) !void {
        const cfg = self.cfg;
        const H = cfg.hidden_size;
        const Q = cfg.qDim();
        const KV = cfg.kvDim();
        const R = cfg.relDim();
        const use_bf16_graph = self.canUseBf16GraphBatched(m);
        const block_stride_elems: usize = if (!use_bf16_graph and self.scratch.bf16_arena)
            (self.scratch_chunk_cap / 2) * H
        else
            self.scratch_chunk_cap * H;
        const block_stride_bytes: u64 = block_stride_elems * @as(u64, if (use_bf16_graph) 2 else 4);
        const kv_slot_stride_elems: u64 = self.kv_slot_bytes / 2;
        const sconv_slot_stride_elems: u64 = self.sconv_slot_bytes / 4;
        const S = self.scratch;
        const sb = &self.scratch_buf;

        var x_cur: u64 = S.x_a;

        self.encodeEmbedLookupRmsNorm(enc, 0, x_cur, m, false, use_bf16_graph);
        enc.memoryBarrier();

        var num_blocks: usize = 0;
        var prelude_num_blocks: usize = 0;
        var num_bank: usize = 0;
        const total_visits = cfg.totalVisits();
        const mh_bytes: u64 = m * H * 4;
        const mh_bf16_bytes: u64 = m * H * 2;
        const mh_act_bytes: u64 = if (use_bf16_graph) mh_bf16_bytes else mh_bytes;
        const use_multi_bar = (H % 4 == 0 and H <= 4096);
        const use_bf16_attn_act = use_bf16_graph or self.canUseBf16AttnAct(m);

        const qr_batched = if (use_bf16_graph) &self.kernels.prepare_qr_heads_batched_bf16_io.? else &self.kernels.prepare_qr_heads_batched.?;
        const kv_batched = if (use_bf16_graph) &self.kernels.kv_short_conv_prep_append_batched_bf16in.? else &self.kernels.kv_short_conv_prep_append_batched.?;
        const sc_batched = if (use_bf16_graph) &self.kernels.short_conv_seq_fused_batched_bf16_io.? else &self.kernels.short_conv_seq_fused_batched.?;
        const sdpa_batched = if (use_bf16_graph) &self.kernels.inkling2_sdpa_decode_gqa_splitk_batched_bf16_io.? else &self.kernels.inkling2_sdpa_decode_gqa_splitk_batched.?;

        for (0..total_visits) |visit| {
            const vinfo = cfg.visitInfo(visit);
            const li = vinfo.layer_idx;
            const L = &self.weights.layers[li];
            const vc = &self.visits[visit];

            if (cfg.num_passes > 1 and visit == cfg.core_start) {
                if (use_bf16_graph) {
                    self.kernels.encodeCopyBf16(enc, sb, x_cur, sb, S.prelude_x, @intCast(m * H));
                } else {
                    try self.kernels.encodeCopyF32(enc, sb, x_cur, sb, S.prelude_x, @intCast(m * H));
                }
                prelude_num_blocks = num_blocks;
            }
            if (vinfo.is_loop_restart) {
                num_bank = 0;
                const skip_start = prelude_num_blocks + 1;
                if (skip_start < num_blocks) {
                    for (skip_start..num_blocks) |bi| {
                        if (use_bf16_graph) {
                            self.kernels.encodeCopyBf16(enc, sb, S.blocks + bi * block_stride_bytes, sb, S.bank + num_bank * block_stride_bytes, @intCast(m * H));
                        } else {
                            try self.kernels.encodeCopyF32(enc, sb, S.blocks + bi * block_stride_bytes, sb, S.bank + num_bank * block_stride_bytes, @intCast(m * H));
                        }
                        num_bank += 1;
                    }
                }
                if (use_bf16_graph) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, null, 0, sb, S.bank + num_bank * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                } else {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.bank + num_bank * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                }
                num_bank += 1;
                const x_next: u64 = if (x_cur == S.x_a) S.x_b else S.x_a;
                if (use_bf16_graph) {
                    self.kernels.encodeCopyBf16(enc, sb, S.prelude_x, sb, x_next, @intCast(m * H));
                } else {
                    try self.kernels.encodeCopyF32(enc, sb, S.prelude_x, sb, x_next, @intCast(m * H));
                }
                x_cur = x_next;
                num_blocks = prelude_num_blocks;
                enc.memoryBarrier();
            }

            const use_messages = (L.is_loop and vinfo.pass_idx > 0 and num_bank > 0);
            if (use_messages) {
                const msg_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_bank),
                    .has_partial = 0,
                    .num_queries = 4,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.bank, null, 0, self.wBuf(self.weights.message_queries), self.weights.message_queries.off + L.loop_idx * 4 * H * 4, null, 0, sb, S.msg, msg_p);
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.bank, null, 0, self.wBuf(self.weights.message_queries), self.weights.message_queries.off + L.loop_idx * 4 * H * 4, null, 0, sb, S.msg, msg_p);
                }
            }

            var q_src_off: u64 = S.q_norm;
            var k_src_off: u64 = S.q_norm;
            var v_src_off: u64 = S.q_norm;

            if (!L.has_attn_query) {
                if (use_bf16_graph) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                } else if (use_bf16_attn_act) {
                    self.kernels.encodeRmsNormToBf16(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                } else {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
            } else if (!use_messages and use_multi_bar) {
                if (L.is_global) {
                    const bar_p = kernels_mod.BlockAttnResMultiParams{
                        .m = @intCast(m),
                        .dim = @intCast(H),
                        .block_stride_elems = @intCast(block_stride_elems),
                        .num_blocks = @intCast(num_blocks),
                        .has_partial = 1,
                        .num_queries = 3,
                        .fuse_rms_norm = 1,
                        .norm_w_stride_elems = @intCast(H),
                        .eps = cfg.rms_norm_eps,
                    };
                    if (use_bf16_graph) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.qkv_norm_packed), L.qkv_norm_packed.off, sb, S.res_qkv, bar_p);
                        q_src_off = S.res_qkv;
                        k_src_off = S.res_qkv + mh_bf16_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bf16_bytes;
                    } else if (use_bf16_attn_act) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Out(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.qkv_norm_packed), L.qkv_norm_packed.off, sb, S.res_qkv, bar_p);
                        q_src_off = S.res_qkv;
                        k_src_off = S.res_qkv + mh_bf16_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bf16_bytes;
                    } else {
                        self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.qkv_norm_packed), L.qkv_norm_packed.off, sb, S.res_qkv, bar_p);
                        q_src_off = S.res_qkv;
                        k_src_off = S.res_qkv + mh_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bytes;
                    }
                } else {
                    const bar_p = kernels_mod.BlockAttnResMultiParams{
                        .m = @intCast(m),
                        .dim = @intCast(H),
                        .block_stride_elems = @intCast(block_stride_elems),
                        .num_blocks = @intCast(num_blocks),
                        .has_partial = 1,
                        .num_queries = 1,
                        .fuse_rms_norm = 1,
                        .norm_w_stride_elems = 0,
                        .eps = cfg.rms_norm_eps,
                    };
                    if (use_bf16_graph) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, bar_p);
                    } else if (use_bf16_attn_act) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Out(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, bar_p);
                    } else {
                        self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, bar_p);
                    }
                }
                enc.memoryBarrier();
            } else {
                const n_q: u32 = if (L.is_global) 3 else 1;
                const bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = n_q,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, null, 0, sb, S.res_qkv, bar_p);
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, null, 0, sb, S.res_qkv, bar_p);
                }
                enc.memoryBarrier();
                const k_res_off = if (L.is_global) S.res_qkv + mh_act_bytes else S.res_qkv;
                const v_res_off = if (L.is_global) S.res_qkv + 2 * mh_act_bytes else S.res_qkv;
                if (use_bf16_graph) {
                    self.encodeMessageGateTripleBf16WithNorm(enc, S.res_qkv, k_res_off, v_res_off, S.msg, S.msg + mh_bf16_bytes, S.msg + 2 * mh_bf16_bytes, L.controllers[0], L.controllers[1], L.controllers[2], L.q_norm, L.k_norm, L.v_norm, S.q_in, S.k_in, S.v_in, S.q_norm, S.k_norm, S.v_norm, m);
                } else {
                    try self.encodeMessageGateTriple(enc, S.res_qkv, k_res_off, v_res_off, S.msg, S.msg + mh_bytes, S.msg + 2 * mh_bytes, L.controllers[0], L.controllers[1], L.controllers[2], S.q_in, S.k_in, S.v_in, m);
                    if (use_bf16_attn_act) {
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.q_in, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.k_in, self.wBuf(L.k_norm), L.k_norm.off, sb, S.k_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.v_in, self.wBuf(L.v_norm), L.v_norm.off, sb, S.v_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    } else {
                        try self.kernels.encodeRmsNorm(enc, sb, S.q_in, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        try self.kernels.encodeRmsNorm(enc, sb, S.k_in, self.wBuf(L.k_norm), L.k_norm.off, sb, S.k_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        try self.kernels.encodeRmsNorm(enc, sb, S.v_in, self.wBuf(L.v_norm), L.v_norm.off, sb, S.v_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();
                }
                q_src_off = S.q_norm;
                k_src_off = S.k_norm;
                v_src_off = S.v_norm;
            }

            // Concurrent batched projections (HINT8 or Wave 9 BF16-IO / Wave 8 BF16-in fused-4 GEMV/NAX!)
            if (self.weights.hint8 != null) {
                try self.encodeAttnProjsHint8(enc, L, vinfo.layer_idx, q_src_off, k_src_off, v_src_off, m, use_bf16_graph or use_bf16_attn_act, use_bf16_graph);
            } else if (use_bf16_graph) {
                self.kernels.encodeLinearFused4Bf16Io(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    self.kernels.encodeLinearFused4Bf16Io(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.k_dyn_w, sb, S.k, sb, S.k, @intCast(m), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                    self.kernels.encodeLinearFused4Bf16Io(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_proj), L.v_proj.off, sb, S.v, sb, S.v_dyn_w, sb, S.v, sb, S.v, @intCast(m), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                } else if (k_src_off == v_src_off) {
                    self.kernels.encodeLinearFused4Bf16Io(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.v, sb, S.k, sb, S.k, @intCast(m), @intCast(H), @intCast(KV), @intCast(KV), 0, 0);
                } else {
                    self.kernels.encodeLinearBf16Io(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                    self.kernels.encodeLinearBf16Io(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                }
            } else if (use_bf16_attn_act) {
                self.kernels.encodeLinearFused4Bf16In(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    self.kernels.encodeLinearFused4Bf16In(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.k_dyn_w, sb, S.k, sb, S.k, @intCast(m), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                    self.kernels.encodeLinearFused4Bf16In(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_proj), L.v_proj.off, sb, S.v, sb, S.v_dyn_w, sb, S.v, sb, S.v, @intCast(m), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                } else if (k_src_off == v_src_off) {
                    self.kernels.encodeLinearFused4Bf16In(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.v, sb, S.k, sb, S.k, @intCast(m), @intCast(H), @intCast(KV), @intCast(KV), 0, 0);
                } else {
                    self.kernels.encodeLinearBf16In(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                    self.kernels.encodeLinearBf16In(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                }
            } else if (self.kernels.bf16_gemm_fused4_f32 != null or self.kernels.bf16_gemv_fused4_multi_f32 != null) {
                self.kernels.encodeLinearFused4(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    self.kernels.encodeLinearFused4(
                        enc,
                        sb,
                        k_src_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_sconv_proj),
                        L.k_sconv_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.k_dyn_w,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                    self.kernels.encodeLinearFused4(
                        enc,
                        sb,
                        v_src_off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_sconv_proj),
                        L.v_sconv_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        sb,
                        S.v,
                        sb,
                        S.v_dyn_w,
                        sb,
                        S.v,
                        sb,
                        S.v,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(cfg.num_key_value_heads * 4),
                        0,
                        0,
                    );
                } else if (k_src_off == v_src_off) {
                    self.kernels.encodeLinearFused4(
                        enc,
                        sb,
                        k_src_off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.v_proj),
                        L.v_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        self.wBuf(L.k_proj),
                        L.k_proj.off,
                        sb,
                        S.k,
                        sb,
                        S.v,
                        sb,
                        S.k,
                        sb,
                        S.k,
                        @intCast(m),
                        @intCast(H),
                        @intCast(KV),
                        @intCast(KV),
                        0,
                        0,
                    );
                } else {
                    try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                    try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                }
            } else {
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.q_proj), L.q_proj.off, null, 0, null, 0, sb, S.q, @intCast(m), @intCast(Q), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m), @intCast(KV), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.r_proj), L.r_proj.off, null, 0, null, 0, sb, S.r, @intCast(m), @intCast(R), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.gate_proj), L.gate_proj.off, null, 0, null, 0, sb, S.gate, @intCast(m), @intCast(Q), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.sink_proj), L.sink_proj.off, null, 0, null, 0, sb, S.sink, @intCast(m), @intCast(cfg.num_attention_heads), @intCast(H), 0.0);
                if (L.is_global) {
                    try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, null, 0, null, 0, sb, S.k_dyn_w, @intCast(m), @intCast(cfg.num_key_value_heads * 4), @intCast(H), 0.0);
                    try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, null, 0, null, 0, sb, S.v_dyn_w, @intCast(m), @intCast(cfg.num_key_value_heads * 4), @intCast(H), 0.0);
                }
            }
            enc.memoryBarrier();

            // Slotted K/V ShortConv + KV Append || Batched Q/R prep
            const kv_bp = kernels_mod.KvShortConvBatchedParams{
                .kv_slot_stride_elems = kv_slot_stride_elems,
                .sconv_slot_stride_elems = sconv_slot_stride_elems,
                .m = @intCast(m),
                .num_kv_heads = @intCast(cfg.num_key_value_heads),
                .head_dim = @intCast(cfg.head_dim),
                .is_dynamic = if (L.is_global) 1 else 0,
                .cache_cap = @intCast(vc.cap),
                .cache_mask = vc.mask,
                .qk_thresh = cfg.qk_l2_clip_threshold,
                .eps = cfg.rms_norm_eps,
            };
            enc.dispatchThreadgroupsFast(
                kv_batched,
                .{ cfg.num_key_value_heads, m, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.k, .index = 0 },
                    .{ .buffer = sb, .offset = S.v, .index = 1 },
                    .{ .buffer = &self.sconv_buf, .offset = vc.k_sconv_off, .index = 2 },
                    .{ .buffer = &self.sconv_buf, .offset = vc.v_sconv_off, .index = 3 },
                    .{ .buffer = self.wBuf(L.k_sconv_w), .offset = L.k_sconv_w.off, .index = 4 },
                    .{ .buffer = self.wBuf(L.v_sconv_w), .offset = L.v_sconv_w.off, .index = 5 },
                    .{ .buffer = sb, .offset = S.k_dyn_w, .index = 6 },
                    .{ .buffer = sb, .offset = S.v_dyn_w, .index = 7 },
                    .{ .buffer = &self.kv_cache_buf, .offset = vc.k_cache_off, .index = 8 },
                    .{ .buffer = &self.kv_cache_buf, .offset = vc.v_cache_off, .index = 9 },
                    .{ .buffer = &self.pos_buf, .index = 10 },
                    .{ .buffer = &self.slot_ids_buf, .index = 11 },
                },
                &.{BytesBinding.fromValue(kernels_mod.KvShortConvBatchedParams, &kv_bp, 12)},
            );
            const qr_p = kernels_mod.PrepQrParams{
                .m = @intCast(m),
                .num_heads = @intCast(cfg.num_attention_heads),
                .head_dim = @intCast(cfg.head_dim),
                .d_rel = @intCast(cfg.d_rel),
                .start_pos = 0,
                .is_global = if (L.is_global) 1 else 0,
                .n_floor = @intCast(cfg.log_scaling_n_floor),
                .log_alpha = cfg.log_scaling_alpha,
                .qk_thresh = cfg.qk_l2_clip_threshold,
                .rel_thresh = cfg.rel_l2_clip_threshold,
            };
            enc.dispatchThreadgroupsFast(
                qr_batched,
                .{ cfg.num_attention_heads, m, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = self.wBuf(L.q_scale), .offset = L.q_scale.off, .index = 1 },
                    .{ .buffer = sb, .offset = S.r, .index = 2 },
                    .{ .buffer = self.wBuf(L.rel_scale), .offset = L.rel_scale.off, .index = 3 },
                    .{ .buffer = &self.pos_buf, .index = 4 },
                },
                &.{BytesBinding.fromValue(kernels_mod.PrepQrParams, &qr_p, 5)},
            );
            enc.memoryBarrier();

            // Slotted GQA Split-K SDPA
            const rel_extent = if (L.is_global) cfg.rel_extent else cfg.sliding_window_size;
            const eff_kv_len = if (L.is_global) (max_pos + 1) else @min(max_pos + 1, cfg.sliding_window_size);
            const num_splits: u32 = chooseSplitK(eff_kv_len);
            const sdpa_bp = kernels_mod.Inkling2SdpaBatchedParams{
                .kv_slot_stride_elems = kv_slot_stride_elems,
                .m = @intCast(m),
                .num_heads = @intCast(cfg.num_attention_heads),
                .num_kv_heads = @intCast(cfg.num_key_value_heads),
                .head_dim = @intCast(cfg.head_dim),
                .d_rel = @intCast(cfg.d_rel),
                .rel_extent = @intCast(rel_extent),
                .window_size = @intCast(cfg.sliding_window_size),
                .is_global = if (L.is_global) 1 else 0,
                .cache_cap = @intCast(vc.cap),
                .cache_mask = vc.mask,
                .num_splits = num_splits,
                .rel_transposed = 1,
            };
            enc.dispatchThreadgroupsFast(
                sdpa_batched,
                .{ cfg.num_key_value_heads, num_splits, m },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = sb, .offset = S.r, .index = 1 },
                    .{ .buffer = sb, .offset = S.gate, .index = 2 },
                    .{ .buffer = sb, .offset = S.sink, .index = 3 },
                    .{ .buffer = &self.kv_cache_buf, .offset = vc.k_cache_off, .index = 4 },
                    .{ .buffer = &self.kv_cache_buf, .offset = vc.v_cache_off, .index = 5 },
                    .{ .buffer = self.wBuf(L.rel_proj_t), .offset = L.rel_proj_t.off, .index = 6 },
                    .{ .buffer = &self.pos_buf, .index = 7 },
                    .{ .buffer = &self.slot_ids_buf, .index = 8 },
                    .{ .buffer = sb, .offset = S.sdpa_partial_ml, .index = 9 },
                    .{ .buffer = sb, .offset = S.sdpa_partial_acc, .index = 10 },
                    .{ .buffer = sb, .offset = S.attn_out, .index = 11 },
                },
                &.{BytesBinding.fromValue(kernels_mod.Inkling2SdpaBatchedParams, &sdpa_bp, 12)},
            );
            if (num_splits > 1) {
                enc.memoryBarrier();
                const comb_p = kernels_mod.Inkling2SdpaHmParams{
                    .m = @intCast(m),
                    .num_heads = @intCast(cfg.num_attention_heads),
                    .num_kv_heads = @intCast(cfg.num_key_value_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .d_rel = @intCast(cfg.d_rel),
                    .rel_extent = @intCast(rel_extent),
                    .window_size = @intCast(cfg.sliding_window_size),
                    .is_global = if (L.is_global) 1 else 0,
                    .cache_cap = @intCast(vc.cap),
                    .cache_mask = vc.mask,
                    .num_splits = num_splits,
                    .rel_transposed = 1,
                };
                const comb_pipe = if (use_bf16_graph) &self.kernels.inkling2_sdpa_splitk_combine_bf16_io.? else &self.kernels.inkling2_sdpa_splitk_combine;
                enc.dispatchThreadgroupsFast(
                    comb_pipe,
                    .{ cfg.num_attention_heads, m, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.sdpa_partial_ml, .index = 0 },
                        .{ .buffer = sb, .offset = S.sdpa_partial_acc, .index = 1 },
                        .{ .buffer = sb, .offset = S.gate, .index = 2 },
                        .{ .buffer = sb, .offset = S.attn_out, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.Inkling2SdpaHmParams, &comb_p, 4)},
                );
            }
            enc.memoryBarrier();

            // o_proj (+ boundary block push)
            if (self.weights.hint8 != null) {
                try self.encodeOProjHint8(enc, L, vinfo.layer_idx, m, use_bf16_graph, use_bf16_graph, x_cur, &num_blocks, block_stride_bytes);
            } else if (use_bf16_graph) {
                self.kernels.encodeLinearBf16Io(enc, sb, S.attn_out, self.wBuf(L.o_proj), L.o_proj.off, null, 0, null, 0, sb, S.o_proj, @intCast(m), @intCast(H), @intCast(Q), 0.0);
                if (L.is_boundary) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    num_blocks += 1;
                }
            } else {
                try self.kernels.encodeLinear(enc, sb, S.attn_out, self.wBuf(L.o_proj), L.o_proj.off, null, 0, null, 0, sb, S.o_proj, @intCast(m), @intCast(H), @intCast(Q), 0.0);
                if (L.is_boundary) {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks * block_stride_bytes, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    num_blocks += 1;
                }
            }
            enc.memoryBarrier();

            // Slotted attn_sconv
            const attn_sc_bp = kernels_mod.ShortConvBatchedParams{
                .sconv_slot_stride_elems = sconv_slot_stride_elems,
                .m = @intCast(m),
                .channels = @intCast(H),
                .add_residual = if (L.is_boundary) 0 else 1,
            };
            enc.dispatchThreadsFast(
                sc_batched,
                .{ H, m, 1 },
                .{ @min(@as(u64, 64), H), 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.o_proj, .index = 0 },
                    .{ .buffer = &self.sconv_buf, .offset = vc.attn_sconv_off, .index = 1 },
                    .{ .buffer = self.wBuf(L.attn_sconv_w), .offset = L.attn_sconv_w.off, .index = 2 },
                    .{ .buffer = sb, .offset = x_cur, .index = 3 },
                    .{ .buffer = sb, .offset = S.residual, .index = 4 },
                    .{ .buffer = &self.slot_ids_buf, .index = 5 },
                },
                &.{BytesBinding.fromValue(kernels_mod.ShortConvBatchedParams, &attn_sc_bp, 6)},
            );
            enc.memoryBarrier();

            // Pre-MLP BAR + MessageGate + Norm (Wave 9 BF16-IO / Wave 8 BF16-out!)
            const use_bf16_mlp_act = use_bf16_graph or self.canUseBf16MlpAct(L, m);
            if (!use_messages and use_multi_bar) {
                const mlp_bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = 1,
                    .fuse_rms_norm = 1,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, mlp_bar_p);
                } else if (use_bf16_mlp_act) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Out(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, mlp_bar_p);
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, mlp_bar_p);
                }
                enc.memoryBarrier();
            } else {
                const mlp_bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = 1,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, null, 0, sb, S.mlp_in, mlp_bar_p);
                    enc.memoryBarrier();
                    if (use_messages) {
                        self.encodeMessageGateSingleBf16WithNorm(enc, S.mlp_in, S.msg + 3 * mh_bf16_bytes, L.controllers[3], L.mlp_norm, S.mlp_in, S.mlp_norm, m);
                    } else {
                        self.kernels.encodeRmsNormBf16Io(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                        enc.memoryBarrier();
                    }
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, null, 0, sb, S.mlp_in, mlp_bar_p);
                    enc.memoryBarrier();
                    if (use_messages) {
                        try self.encodeMessageGateSingle(enc, S.mlp_in, S.msg + 3 * mh_bytes, L.controllers[3], S.mlp_in, m);
                    }
                    if (use_bf16_mlp_act) {
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    } else {
                        try self.kernels.encodeRmsNorm(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m), @intCast(H), cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();
                }
            }

            // Router (Wave 10 fused BF16-in TopK for m<=16 / BF16-in linear + TopK) + MoE
            try self.encodeRouter(enc, L, m, use_bf16_mlp_act);

            const fuse_reduce = self.encodeMoeBlock(enc, L, m, use_bf16_mlp_act, use_bf16_graph, true);
            enc.memoryBarrier();

            // Slotted mlp_sconv + Residual Add -> x_cur
            const mlp_sc_bp = kernels_mod.ShortConvBatchedParams{
                .sconv_slot_stride_elems = sconv_slot_stride_elems,
                .m = @intCast(m),
                .channels = @intCast(H),
                .add_residual = 1,
            };
            const mlp_sc_bufs = [_]metal.BufferBinding{
                .{ .buffer = sb, .offset = if (fuse_reduce) S.moe_down_out else S.moe_out, .index = 0 },
                .{ .buffer = &self.sconv_buf, .offset = vc.mlp_sconv_off, .index = 1 },
                .{ .buffer = self.wBuf(L.mlp_sconv_w), .offset = L.mlp_sconv_w.off, .index = 2 },
                .{ .buffer = sb, .offset = S.residual, .index = 3 },
                .{ .buffer = sb, .offset = x_cur, .index = 4 },
                .{ .buffer = &self.slot_ids_buf, .index = 5 },
                .{ .buffer = sb, .offset = S.expert_weights, .index = 7 },
            };
            const threads = if (fuse_reduce) H / 4 else H;
            enc.dispatchThreadsFast(
                if (fuse_reduce) &self.kernels.moe_reduce8_short_conv_batched_bf16_io.? else sc_batched,
                .{ threads, m, 1 },
                .{ @min(@as(u64, 64), threads), 1, 1 },
                if (fuse_reduce) &mlp_sc_bufs else mlp_sc_bufs[0..6],
                &.{BytesBinding.fromValue(kernels_mod.ShortConvBatchedParams, &mlp_sc_bp, 6)},
            );
            enc.memoryBarrier();
        }

        // Final BlockAttnRes + Final RMSNorm (F32 final_h!) + Batched Unembed (reads 922 MB unembed ONCE for all B streams!)
        const final_bar_p = kernels_mod.BlockAttnResMultiParams{
            .m = @intCast(m),
            .dim = @intCast(H),
            .block_stride_elems = @intCast(block_stride_elems),
            .num_blocks = @intCast(num_blocks),
            .has_partial = 1,
            .num_queries = 1,
            .fuse_rms_norm = 1,
            .norm_w_stride_elems = 0,
            .eps = cfg.rms_norm_eps,
        };
        if (use_bf16_graph) {
            self.kernels.encodeBlockAttnResidualMultiBf16In(enc, sb, S.blocks, sb, x_cur, self.wBuf(self.weights.final_query), self.weights.final_query.off, self.wBuf(self.weights.final_norm), self.weights.final_norm.off, sb, S.final_h, final_bar_p);
        } else {
            self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, x_cur, self.wBuf(self.weights.final_query), self.weights.final_query.off, self.wBuf(self.weights.final_norm), self.weights.final_norm.off, sb, S.final_h, final_bar_p);
        }
        enc.memoryBarrier();

        if (self.weights.hint8 != null) {
            self.encodeUnembedHint8(enc, S.final_h, m, unembed_mode);
        } else switch (unembed_mode) {
            .none => {},
            .greedy_argmax => {
                // Single-pass native BF16-in NAX unembed+argmax across all B=2..8 streams (skips logits store & argmax_rows!)
                self.kernels.encodeUnembedArgmaxWithBf16Scratch(
                    enc,
                    sb,
                    S.final_h,
                    sb,
                    S.unembed_x_bf16,
                    &self.weights.trunk_buf,
                    self.weights.unembed_off,
                    sb,
                    S.unembed_partial_vals,
                    sb,
                    S.unembed_partial_ids,
                    sb,
                    S.unembed_partial_flags,
                    &self.argmax_ids_buf,
                    0,
                    &self.argmax_vals_buf,
                    0,
                    &self.argmax_flags_buf,
                    0,
                    @intCast(m),
                    @intCast(cfg.unpadded_vocab_size),
                    @intCast(H),
                    0,
                );
            },
            .logits, .topk_sumexp => {
                try self.kernels.encodeLinear(enc, sb, S.final_h, &self.weights.trunk_buf, self.weights.unembed_off, null, 0, null, 0, &self.logits_buf, 0, @intCast(m), @intCast(cfg.unpadded_vocab_size), @intCast(H), cfg.final_logit_softcapping);
            },
        }
    }

    /// Encodes a single-CB multi-slot batched speculative verify pass (`B = 2..MAX_SPEC_BATCH_SLOTS`,
    /// `m_total <= MAX_SPEC_BATCH_TOTAL_TOKENS = 16`), sharing all model weights 1x across all
    /// verified draft+anchor tokens while isolating per-slot KV, ShortConv, and verify snapshots.
    fn encodeBatchedSpecVerify(
        self: *Inkling2Session,
        enc: *metal.ComputeEncoder,
        num_slots: usize,
        m_total: usize,
        max_pos: usize,
        capture_taps: bool,
        unembed_mode: UnembedMode,
    ) !void {
        const cfg = self.cfg;
        const H = cfg.hidden_size;
        const Q = cfg.qDim();
        const KV = cfg.kvDim();
        const R = cfg.relDim();
        const use_bf16_graph = self.canUseBf16GraphBatchedSpec(m_total);
        const block_stride_elems: usize = if (!use_bf16_graph and self.scratch.bf16_arena)
            (self.scratch_chunk_cap / 2) * H
        else
            self.scratch_chunk_cap * H;
        const block_stride_bytes: u64 = block_stride_elems * @as(u64, if (use_bf16_graph) 2 else 4);
        const tap_stride_bytes: u64 = self.scratch_chunk_cap * H * 4;
        const kv_slot_stride_elems: u64 = self.kv_slot_bytes / 2;
        const sconv_slot_stride_elems: u64 = self.sconv_slot_bytes / 4;
        const sconv_snap_slot_stride_elems: u64 = self.sconv_snap_slot_bytes / 4;
        const S = self.scratch;
        const sb = &self.scratch_buf;
        const want_taps = capture_taps and (cfg.has_dspark or self.dflash2 != null) and self.taps_buf != null;
        const tap_ids: []const usize = if (self.dflash2) |*df|
            df.cfg.target_layer_ids[0..df.cfg.tap_count]
        else
            cfg.dspark.target_layer_ids[0..cfg.dspark.tap_count];

        var x_cur: u64 = S.x_a;

        self.encodeEmbedLookupRmsNorm(enc, 0, x_cur, m_total, false, use_bf16_graph);
        enc.memoryBarrier();

        var num_blocks: usize = 0;
        var prelude_num_blocks: usize = 0;
        var num_bank: usize = 0;
        const total_visits = cfg.totalVisits();
        const mh_bytes: u64 = m_total * H * 4;
        const mh_bf16_bytes: u64 = m_total * H * 2;
        const mh_act_bytes: u64 = if (use_bf16_graph) mh_bf16_bytes else mh_bytes;
        const use_multi_bar = (H % 4 == 0 and H <= 4096);
        const use_bf16_attn_act = use_bf16_graph or self.canUseBf16AttnAct(m_total);

        const qr_batched = if (use_bf16_graph) &self.kernels.prepare_qr_heads_batched_bf16_io.? else &self.kernels.prepare_qr_heads_batched.?;
        const kv_spec_batched = if (use_bf16_graph) &self.kernels.kv_short_conv_prep_append_batched_spec_bf16in.? else &self.kernels.kv_short_conv_prep_append_batched_spec.?;
        const sc_spec_batched = if (use_bf16_graph) &self.kernels.short_conv_seq_fused_batched_spec_bf16_io.? else &self.kernels.short_conv_seq_fused_batched_spec.?;

        for (0..total_visits) |visit| {
            const vinfo = cfg.visitInfo(visit);
            const li = vinfo.layer_idx;
            const L = &self.weights.layers[li];
            const vc = &self.visits[visit];

            if (want_taps) {
                for (tap_ids, 0..) |tid, t_slot| {
                    if (tid == visit) {
                        if (use_bf16_graph) {
                            self.kernels.encodeCopyBf16ToF32(enc, sb, x_cur, &self.taps_buf.?, t_slot * tap_stride_bytes, @intCast(m_total * H));
                        } else {
                            try self.kernels.encodeCopyF32(enc, sb, x_cur, &self.taps_buf.?, t_slot * tap_stride_bytes, @intCast(m_total * H));
                        }
                    }
                }
            }
            if (cfg.num_passes > 1 and visit == cfg.core_start) {
                if (use_bf16_graph) {
                    self.kernels.encodeCopyBf16(enc, sb, x_cur, sb, S.prelude_x, @intCast(m_total * H));
                } else {
                    try self.kernels.encodeCopyF32(enc, sb, x_cur, sb, S.prelude_x, @intCast(m_total * H));
                }
                prelude_num_blocks = num_blocks;
            }
            if (vinfo.is_loop_restart) {
                num_bank = 0;
                const skip_start = prelude_num_blocks + 1;
                if (skip_start < num_blocks) {
                    for (skip_start..num_blocks) |bi| {
                        if (use_bf16_graph) {
                            self.kernels.encodeCopyBf16(enc, sb, S.blocks + bi * block_stride_bytes, sb, S.bank + num_bank * block_stride_bytes, @intCast(m_total * H));
                        } else {
                            try self.kernels.encodeCopyF32(enc, sb, S.blocks + bi * block_stride_bytes, sb, S.bank + num_bank * block_stride_bytes, @intCast(m_total * H));
                        }
                        num_bank += 1;
                    }
                }
                if (use_bf16_graph) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, null, 0, sb, S.bank + num_bank * block_stride_bytes, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                } else {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.bank + num_bank * block_stride_bytes, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                }
                num_bank += 1;
                const x_next: u64 = if (x_cur == S.x_a) S.x_b else S.x_a;
                if (use_bf16_graph) {
                    self.kernels.encodeCopyBf16(enc, sb, S.prelude_x, sb, x_next, @intCast(m_total * H));
                } else {
                    try self.kernels.encodeCopyF32(enc, sb, S.prelude_x, sb, x_next, @intCast(m_total * H));
                }
                x_cur = x_next;
                num_blocks = prelude_num_blocks;
                enc.memoryBarrier();
            }

            const use_messages = (L.is_loop and vinfo.pass_idx > 0 and num_bank > 0);
            if (use_messages) {
                const msg_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m_total),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_bank),
                    .has_partial = 0,
                    .num_queries = 4,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.bank, null, 0, self.wBuf(self.weights.message_queries), self.weights.message_queries.off + L.loop_idx * 4 * H * 4, null, 0, sb, S.msg, msg_p);
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.bank, null, 0, self.wBuf(self.weights.message_queries), self.weights.message_queries.off + L.loop_idx * 4 * H * 4, null, 0, sb, S.msg, msg_p);
                }
            }

            var q_src_off: u64 = S.q_norm;
            var k_src_off: u64 = S.q_norm;
            var v_src_off: u64 = S.q_norm;

            if (!L.has_attn_query) {
                if (use_bf16_graph) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                } else if (use_bf16_attn_act) {
                    self.kernels.encodeRmsNormToBf16(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                } else {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                }
                enc.memoryBarrier();
            } else if (!use_messages and use_multi_bar) {
                if (L.is_global) {
                    const bar_p = kernels_mod.BlockAttnResMultiParams{
                        .m = @intCast(m_total),
                        .dim = @intCast(H),
                        .block_stride_elems = @intCast(block_stride_elems),
                        .num_blocks = @intCast(num_blocks),
                        .has_partial = 1,
                        .num_queries = 3,
                        .fuse_rms_norm = 1,
                        .norm_w_stride_elems = @intCast(H),
                        .eps = cfg.rms_norm_eps,
                    };
                    if (use_bf16_graph) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.qkv_norm_packed), L.qkv_norm_packed.off, sb, S.res_qkv, bar_p);
                        q_src_off = S.res_qkv;
                        k_src_off = S.res_qkv + mh_bf16_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bf16_bytes;
                    } else if (use_bf16_attn_act) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Out(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.qkv_norm_packed), L.qkv_norm_packed.off, sb, S.res_qkv, bar_p);
                        q_src_off = S.res_qkv;
                        k_src_off = S.res_qkv + mh_bf16_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bf16_bytes;
                    } else {
                        self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.qkv_norm_packed), L.qkv_norm_packed.off, sb, S.res_qkv, bar_p);
                        q_src_off = S.res_qkv;
                        k_src_off = S.res_qkv + mh_bytes;
                        v_src_off = S.res_qkv + 2 * mh_bytes;
                    }
                } else {
                    const bar_p = kernels_mod.BlockAttnResMultiParams{
                        .m = @intCast(m_total),
                        .dim = @intCast(H),
                        .block_stride_elems = @intCast(block_stride_elems),
                        .num_blocks = @intCast(num_blocks),
                        .has_partial = 1,
                        .num_queries = 1,
                        .fuse_rms_norm = 1,
                        .norm_w_stride_elems = 0,
                        .eps = cfg.rms_norm_eps,
                    };
                    if (use_bf16_graph) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, bar_p);
                    } else if (use_bf16_attn_act) {
                        self.kernels.encodeBlockAttnResidualMultiBf16Out(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, bar_p);
                    } else {
                        self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, bar_p);
                    }
                }
                enc.memoryBarrier();
            } else {
                const n_q: u32 = if (L.is_global) 3 else 1;
                const bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m_total),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = n_q,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, null, 0, sb, S.res_qkv, bar_p);
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, x_cur, self.wBuf(L.attn_query), L.attn_query.off, null, 0, sb, S.res_qkv, bar_p);
                }
                enc.memoryBarrier();
                const k_res_off = if (L.is_global) S.res_qkv + mh_act_bytes else S.res_qkv;
                const v_res_off = if (L.is_global) S.res_qkv + 2 * mh_act_bytes else S.res_qkv;
                if (use_bf16_graph) {
                    self.encodeMessageGateTripleBf16WithNorm(enc, S.res_qkv, k_res_off, v_res_off, S.msg, S.msg + mh_bf16_bytes, S.msg + 2 * mh_bf16_bytes, L.controllers[0], L.controllers[1], L.controllers[2], L.q_norm, L.k_norm, L.v_norm, S.q_in, S.k_in, S.v_in, S.q_norm, S.k_norm, S.v_norm, m_total);
                } else {
                    try self.encodeMessageGateTriple(enc, S.res_qkv, k_res_off, v_res_off, S.msg, S.msg + mh_bytes, S.msg + 2 * mh_bytes, L.controllers[0], L.controllers[1], L.controllers[2], S.q_in, S.k_in, S.v_in, m_total);
                    if (use_bf16_attn_act) {
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.q_in, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.k_in, self.wBuf(L.k_norm), L.k_norm.off, sb, S.k_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.v_in, self.wBuf(L.v_norm), L.v_norm.off, sb, S.v_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                    } else {
                        try self.kernels.encodeRmsNorm(enc, sb, S.q_in, self.wBuf(L.q_norm), L.q_norm.off, sb, S.q_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                        try self.kernels.encodeRmsNorm(enc, sb, S.k_in, self.wBuf(L.k_norm), L.k_norm.off, sb, S.k_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                        try self.kernels.encodeRmsNorm(enc, sb, S.v_in, self.wBuf(L.v_norm), L.v_norm.off, sb, S.v_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();
                }
                q_src_off = S.q_norm;
                k_src_off = S.k_norm;
                v_src_off = S.v_norm;
            }

            if (self.weights.hint8 != null) {
                try self.encodeAttnProjsHint8(enc, L, vinfo.layer_idx, q_src_off, k_src_off, v_src_off, m_total, use_bf16_graph or use_bf16_attn_act, use_bf16_graph);
            } else if (use_bf16_graph) {
                self.kernels.encodeLinearFused4Bf16Io(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m_total),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    self.kernels.encodeLinearFused4Bf16Io(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.k_dyn_w, sb, S.k, sb, S.k, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                    self.kernels.encodeLinearFused4Bf16Io(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_proj), L.v_proj.off, sb, S.v, sb, S.v_dyn_w, sb, S.v, sb, S.v, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                } else if (k_src_off == v_src_off) {
                    self.kernels.encodeLinearFused4Bf16Io(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.v, sb, S.k, sb, S.k, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(KV), 0, 0);
                } else {
                    self.kernels.encodeLinearBf16Io(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m_total), @intCast(KV), @intCast(H), 0.0);
                    self.kernels.encodeLinearBf16Io(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m_total), @intCast(KV), @intCast(H), 0.0);
                }
            } else if (use_bf16_attn_act) {
                self.kernels.encodeLinearFused4Bf16In(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m_total),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    self.kernels.encodeLinearFused4Bf16In(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.k_dyn_w, sb, S.k, sb, S.k, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                    self.kernels.encodeLinearFused4Bf16In(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_proj), L.v_proj.off, sb, S.v, sb, S.v_dyn_w, sb, S.v, sb, S.v, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                } else if (k_src_off == v_src_off) {
                    self.kernels.encodeLinearFused4Bf16In(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.v, sb, S.k, sb, S.k, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(KV), 0, 0);
                } else {
                    self.kernels.encodeLinearBf16In(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m_total), @intCast(KV), @intCast(H), 0.0);
                    self.kernels.encodeLinearBf16In(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m_total), @intCast(KV), @intCast(H), 0.0);
                }
            } else if (self.kernels.bf16_gemm_fused4_f32 != null or self.kernels.bf16_gemv_fused4_multi_f32 != null) {
                self.kernels.encodeLinearFused4(
                    enc,
                    sb,
                    q_src_off,
                    self.wBuf(L.q_proj),
                    L.q_proj.off,
                    self.wBuf(L.r_proj),
                    L.r_proj.off,
                    self.wBuf(L.gate_proj),
                    L.gate_proj.off,
                    self.wBuf(L.sink_proj),
                    L.sink_proj.off,
                    sb,
                    S.q,
                    sb,
                    S.r,
                    sb,
                    S.gate,
                    sb,
                    S.sink,
                    @intCast(m_total),
                    @intCast(H),
                    @intCast(Q),
                    @intCast(R),
                    @intCast(Q),
                    @intCast(cfg.num_attention_heads),
                );
                if (L.is_global) {
                    self.kernels.encodeLinearFused4(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.k_dyn_w, sb, S.k, sb, S.k, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                    self.kernels.encodeLinearFused4(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.v_proj), L.v_proj.off, sb, S.v, sb, S.v_dyn_w, sb, S.v, sb, S.v, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(cfg.num_key_value_heads * 4), 0, 0);
                } else if (k_src_off == v_src_off) {
                    self.kernels.encodeLinearFused4(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.v_proj), L.v_proj.off, self.wBuf(L.k_proj), L.k_proj.off, self.wBuf(L.k_proj), L.k_proj.off, sb, S.k, sb, S.v, sb, S.k, sb, S.k, @intCast(m_total), @intCast(H), @intCast(KV), @intCast(KV), 0, 0);
                } else {
                    try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m_total), @intCast(KV), @intCast(H), 0.0);
                    try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m_total), @intCast(KV), @intCast(H), 0.0);
                }
            } else {
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.q_proj), L.q_proj.off, null, 0, null, 0, sb, S.q, @intCast(m_total), @intCast(Q), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_proj), L.k_proj.off, null, 0, null, 0, sb, S.k, @intCast(m_total), @intCast(KV), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_proj), L.v_proj.off, null, 0, null, 0, sb, S.v, @intCast(m_total), @intCast(KV), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.r_proj), L.r_proj.off, null, 0, null, 0, sb, S.r, @intCast(m_total), @intCast(R), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.gate_proj), L.gate_proj.off, null, 0, null, 0, sb, S.gate, @intCast(m_total), @intCast(Q), @intCast(H), 0.0);
                try self.kernels.encodeLinear(enc, sb, q_src_off, self.wBuf(L.sink_proj), L.sink_proj.off, null, 0, null, 0, sb, S.sink, @intCast(m_total), @intCast(cfg.num_attention_heads), @intCast(H), 0.0);
                if (L.is_global) {
                    try self.kernels.encodeLinear(enc, sb, k_src_off, self.wBuf(L.k_sconv_proj), L.k_sconv_proj.off, null, 0, null, 0, sb, S.k_dyn_w, @intCast(m_total), @intCast(cfg.num_key_value_heads * 4), @intCast(H), 0.0);
                    try self.kernels.encodeLinear(enc, sb, v_src_off, self.wBuf(L.v_sconv_proj), L.v_sconv_proj.off, null, 0, null, 0, sb, S.v_dyn_w, @intCast(m_total), @intCast(cfg.num_key_value_heads * 4), @intCast(H), 0.0);
                }
            }
            enc.memoryBarrier();

            // Multi-token-per-slot K/V ShortConv + KV Append + per-slot snapshot save || Batched Q/R prep
            const kv_bsp = kernels_mod.KvShortConvBatchedSpecParams{
                .num_slots = @intCast(num_slots),
                .num_kv_heads = @intCast(cfg.num_key_value_heads),
                .head_dim = @intCast(cfg.head_dim),
                .is_dynamic = if (L.is_global) 1 else 0,
                .save_per_token = 1,
                .cache_cap = @intCast(vc.cap),
                .cache_mask = vc.mask,
                .qk_thresh = cfg.qk_l2_clip_threshold,
                .eps = cfg.rms_norm_eps,
                .sconv_slot_stride_elems = sconv_slot_stride_elems,
                .sconv_snap_slot_stride_elems = sconv_snap_slot_stride_elems,
                .kv_slot_stride_elems = kv_slot_stride_elems,
            };
            enc.dispatchThreadgroupsFast(
                kv_spec_batched,
                .{ cfg.num_key_value_heads, num_slots, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.k, .index = 0 },
                    .{ .buffer = sb, .offset = S.v, .index = 1 },
                    .{ .buffer = &self.sconv_buf, .offset = vc.k_sconv_off, .index = 2 },
                    .{ .buffer = &self.sconv_buf, .offset = vc.v_sconv_off, .index = 3 },
                    .{ .buffer = self.wBuf(L.k_sconv_w), .offset = L.k_sconv_w.off, .index = 4 },
                    .{ .buffer = self.wBuf(L.v_sconv_w), .offset = L.v_sconv_w.off, .index = 5 },
                    .{ .buffer = sb, .offset = S.k_dyn_w, .index = 6 },
                    .{ .buffer = sb, .offset = S.v_dyn_w, .index = 7 },
                    .{ .buffer = &self.sconv_snap_buf, .offset = vc.k_sconv_snap_off, .index = 8 },
                    .{ .buffer = &self.sconv_snap_buf, .offset = vc.v_sconv_snap_off, .index = 9 },
                    .{ .buffer = &self.kv_cache_buf, .offset = vc.k_cache_off, .index = 10 },
                    .{ .buffer = &self.kv_cache_buf, .offset = vc.v_cache_off, .index = 11 },
                    .{ .buffer = &self.pos_buf, .index = 12 },
                    .{ .buffer = &self.slot_meta_buf, .index = 13 },
                },
                &.{BytesBinding.fromValue(kernels_mod.KvShortConvBatchedSpecParams, &kv_bsp, 14)},
            );
            const qr_p = kernels_mod.PrepQrParams{
                .m = @intCast(m_total),
                .num_heads = @intCast(cfg.num_attention_heads),
                .head_dim = @intCast(cfg.head_dim),
                .d_rel = @intCast(cfg.d_rel),
                .start_pos = 0,
                .is_global = if (L.is_global) 1 else 0,
                .n_floor = @intCast(cfg.log_scaling_n_floor),
                .log_alpha = cfg.log_scaling_alpha,
                .qk_thresh = cfg.qk_l2_clip_threshold,
                .rel_thresh = cfg.rel_l2_clip_threshold,
            };
            enc.dispatchThreadgroupsFast(
                qr_batched,
                .{ cfg.num_attention_heads, m_total, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.q, .index = 0 },
                    .{ .buffer = self.wBuf(L.q_scale), .offset = L.q_scale.off, .index = 1 },
                    .{ .buffer = sb, .offset = S.r, .index = 2 },
                    .{ .buffer = self.wBuf(L.rel_scale), .offset = L.rel_scale.off, .index = 3 },
                    .{ .buffer = &self.pos_buf, .index = 4 },
                },
                &.{BytesBinding.fromValue(kernels_mod.PrepQrParams, &qr_p, 5)},
            );
            enc.memoryBarrier();

            // Multi-token-per-slot GQA Split-K SDPA (Wave 9 BF16-IO / Wave 7 F32 single KV pass per slot!)
            const rel_extent = if (L.is_global) cfg.rel_extent else cfg.sliding_window_size;
            const eff_kv_len = if (L.is_global) (max_pos + 1) else @min(max_pos + 1, cfg.sliding_window_size);
            const num_splits: u32 = chooseSplitK(eff_kv_len);
            const sdpa_spec_opt = if (use_bf16_graph)
                self.kernels.inkling2_sdpa_verify_gqa_splitk_batched_bf16_io
            else
                self.kernels.inkling2_sdpa_verify_gqa_splitk_batched;
            if (sdpa_spec_opt) |*sdpa_spec_pipe| {
                const sdpa_bsp = kernels_mod.Inkling2SdpaBatchedSpecParams{
                    .num_slots = @intCast(num_slots),
                    .num_heads = @intCast(cfg.num_attention_heads),
                    .num_kv_heads = @intCast(cfg.num_key_value_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .d_rel = @intCast(cfg.d_rel),
                    .rel_extent = @intCast(rel_extent),
                    .window_size = @intCast(cfg.sliding_window_size),
                    .is_global = if (L.is_global) 1 else 0,
                    .cache_cap = @intCast(vc.cap),
                    .cache_mask = vc.mask,
                    .num_splits = num_splits,
                    .rel_transposed = 1,
                    .kv_slot_stride_elems = kv_slot_stride_elems,
                };
                enc.dispatchThreadgroupsFast(
                    sdpa_spec_pipe,
                    .{ cfg.num_key_value_heads, num_splits, num_slots },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.q, .index = 0 },
                        .{ .buffer = sb, .offset = S.r, .index = 1 },
                        .{ .buffer = sb, .offset = S.gate, .index = 2 },
                        .{ .buffer = sb, .offset = S.sink, .index = 3 },
                        .{ .buffer = &self.kv_cache_buf, .offset = vc.k_cache_off, .index = 4 },
                        .{ .buffer = &self.kv_cache_buf, .offset = vc.v_cache_off, .index = 5 },
                        .{ .buffer = self.wBuf(L.rel_proj_t), .offset = L.rel_proj_t.off, .index = 6 },
                        .{ .buffer = &self.pos_buf, .index = 7 },
                        .{ .buffer = &self.slot_meta_buf, .index = 8 },
                        .{ .buffer = sb, .offset = S.sdpa_partial_ml, .index = 9 },
                        .{ .buffer = sb, .offset = S.sdpa_partial_acc, .index = 10 },
                        .{ .buffer = sb, .offset = S.attn_out, .index = 11 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.Inkling2SdpaBatchedSpecParams, &sdpa_bsp, 12)},
                );
            } else {
                const sdpa_bp = kernels_mod.Inkling2SdpaBatchedParams{
                    .kv_slot_stride_elems = kv_slot_stride_elems,
                    .m = @intCast(m_total),
                    .num_heads = @intCast(cfg.num_attention_heads),
                    .num_kv_heads = @intCast(cfg.num_key_value_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .d_rel = @intCast(cfg.d_rel),
                    .rel_extent = @intCast(rel_extent),
                    .window_size = @intCast(cfg.sliding_window_size),
                    .is_global = if (L.is_global) 1 else 0,
                    .cache_cap = @intCast(vc.cap),
                    .cache_mask = vc.mask,
                    .num_splits = num_splits,
                    .rel_transposed = 1,
                };
                const sdpa_dec_batched = if (use_bf16_graph)
                    &self.kernels.inkling2_sdpa_decode_gqa_splitk_batched_bf16_io.?
                else
                    &self.kernels.inkling2_sdpa_decode_gqa_splitk_batched.?;
                enc.dispatchThreadgroupsFast(
                    sdpa_dec_batched,
                    .{ cfg.num_key_value_heads, num_splits, m_total },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.q, .index = 0 },
                        .{ .buffer = sb, .offset = S.r, .index = 1 },
                        .{ .buffer = sb, .offset = S.gate, .index = 2 },
                        .{ .buffer = sb, .offset = S.sink, .index = 3 },
                        .{ .buffer = &self.kv_cache_buf, .offset = vc.k_cache_off, .index = 4 },
                        .{ .buffer = &self.kv_cache_buf, .offset = vc.v_cache_off, .index = 5 },
                        .{ .buffer = self.wBuf(L.rel_proj_t), .offset = L.rel_proj_t.off, .index = 6 },
                        .{ .buffer = &self.pos_buf, .index = 7 },
                        .{ .buffer = &self.slot_ids_buf, .index = 8 },
                        .{ .buffer = sb, .offset = S.sdpa_partial_ml, .index = 9 },
                        .{ .buffer = sb, .offset = S.sdpa_partial_acc, .index = 10 },
                        .{ .buffer = sb, .offset = S.attn_out, .index = 11 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.Inkling2SdpaBatchedParams, &sdpa_bp, 12)},
                );
            }
            if (num_splits > 1) {
                enc.memoryBarrier();
                const comb_p = kernels_mod.Inkling2SdpaHmParams{
                    .m = @intCast(m_total),
                    .num_heads = @intCast(cfg.num_attention_heads),
                    .num_kv_heads = @intCast(cfg.num_key_value_heads),
                    .head_dim = @intCast(cfg.head_dim),
                    .d_rel = @intCast(cfg.d_rel),
                    .rel_extent = @intCast(rel_extent),
                    .window_size = @intCast(cfg.sliding_window_size),
                    .is_global = if (L.is_global) 1 else 0,
                    .cache_cap = @intCast(vc.cap),
                    .cache_mask = vc.mask,
                    .num_splits = num_splits,
                    .rel_transposed = 1,
                };
                const comb_pipe = if (use_bf16_graph) &self.kernels.inkling2_sdpa_splitk_combine_bf16_io.? else &self.kernels.inkling2_sdpa_splitk_combine;
                enc.dispatchThreadgroupsFast(
                    comb_pipe,
                    .{ cfg.num_attention_heads, m_total, 1 },
                    .{ 128, 1, 1 },
                    &.{
                        .{ .buffer = sb, .offset = S.sdpa_partial_ml, .index = 0 },
                        .{ .buffer = sb, .offset = S.sdpa_partial_acc, .index = 1 },
                        .{ .buffer = sb, .offset = S.gate, .index = 2 },
                        .{ .buffer = sb, .offset = S.attn_out, .index = 3 },
                    },
                    &.{BytesBinding.fromValue(kernels_mod.Inkling2SdpaHmParams, &comb_p, 4)},
                );
            }
            enc.memoryBarrier();

            // o_proj (+ boundary block push)
            if (self.weights.hint8 != null) {
                try self.encodeOProjHint8(enc, L, vinfo.layer_idx, m_total, use_bf16_graph, use_bf16_graph, x_cur, &num_blocks, block_stride_bytes);
            } else if (use_bf16_graph) {
                self.kernels.encodeLinearBf16Io(enc, sb, S.attn_out, self.wBuf(L.o_proj), L.o_proj.off, null, 0, null, 0, sb, S.o_proj, @intCast(m_total), @intCast(H), @intCast(Q), 0.0);
                if (L.is_boundary) {
                    self.kernels.encodeRmsNormBf16Io(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks * block_stride_bytes, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                    num_blocks += 1;
                }
            } else {
                try self.kernels.encodeLinear(enc, sb, S.attn_out, self.wBuf(L.o_proj), L.o_proj.off, null, 0, null, 0, sb, S.o_proj, @intCast(m_total), @intCast(H), @intCast(Q), 0.0);
                if (L.is_boundary) {
                    try self.kernels.encodeRmsNorm(enc, sb, x_cur, null, 0, sb, S.blocks + num_blocks * block_stride_bytes, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                    num_blocks += 1;
                }
            }
            enc.memoryBarrier();

            // Multi-token-per-slot attn_sconv (+ snapshot save + zero-dispatch rollback)
            const attn_sc_bsp = kernels_mod.ShortConvBatchedSpecParams{
                .num_slots = @intCast(num_slots),
                .channels = @intCast(H),
                .add_residual = if (L.is_boundary) 0 else 1,
                .save_per_token = 1,
                .sconv_slot_stride_elems = sconv_slot_stride_elems,
                .sconv_snap_slot_stride_elems = sconv_snap_slot_stride_elems,
            };
            enc.dispatchThreadsFast(
                sc_spec_batched,
                .{ H, num_slots, 1 },
                .{ @min(@as(u64, 64), H), 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.o_proj, .index = 0 },
                    .{ .buffer = &self.sconv_buf, .offset = vc.attn_sconv_off, .index = 1 },
                    .{ .buffer = self.wBuf(L.attn_sconv_w), .offset = L.attn_sconv_w.off, .index = 2 },
                    .{ .buffer = sb, .offset = x_cur, .index = 3 },
                    .{ .buffer = sb, .offset = S.residual, .index = 4 },
                    .{ .buffer = &self.sconv_snap_buf, .offset = vc.attn_sconv_snap_off, .index = 5 },
                    .{ .buffer = &self.slot_meta_buf, .index = 6 },
                },
                &.{BytesBinding.fromValue(kernels_mod.ShortConvBatchedSpecParams, &attn_sc_bsp, 7)},
            );
            enc.memoryBarrier();

            // Pre-MLP BAR + MessageGate + Norm (Wave 9 BF16-IO / Wave 8 BF16-out!)
            const use_bf16_mlp_act = use_bf16_graph or self.canUseBf16MlpAct(L, m_total);
            if (!use_messages and use_multi_bar) {
                const mlp_bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m_total),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = 1,
                    .fuse_rms_norm = 1,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, mlp_bar_p);
                } else if (use_bf16_mlp_act) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Out(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, mlp_bar_p);
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, mlp_bar_p);
                }
                enc.memoryBarrier();
            } else {
                const mlp_bar_p = kernels_mod.BlockAttnResMultiParams{
                    .m = @intCast(m_total),
                    .dim = @intCast(H),
                    .block_stride_elems = @intCast(block_stride_elems),
                    .num_blocks = @intCast(num_blocks),
                    .has_partial = 1,
                    .num_queries = 1,
                    .fuse_rms_norm = 0,
                    .norm_w_stride_elems = 0,
                    .eps = cfg.rms_norm_eps,
                };
                if (use_bf16_graph) {
                    self.kernels.encodeBlockAttnResidualMultiBf16Io(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, null, 0, sb, S.mlp_in, mlp_bar_p);
                    enc.memoryBarrier();
                    if (use_messages) {
                        self.encodeMessageGateSingleBf16WithNorm(enc, S.mlp_in, S.msg + 3 * mh_bf16_bytes, L.controllers[3], L.mlp_norm, S.mlp_in, S.mlp_norm, m_total);
                    } else {
                        self.kernels.encodeRmsNormBf16Io(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                        enc.memoryBarrier();
                    }
                } else {
                    self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, S.residual, self.wBuf(L.mlp_query), L.mlp_query.off, null, 0, sb, S.mlp_in, mlp_bar_p);
                    enc.memoryBarrier();
                    if (use_messages) {
                        try self.encodeMessageGateSingle(enc, S.mlp_in, S.msg + 3 * mh_bytes, L.controllers[3], S.mlp_in, m_total);
                    }
                    if (use_bf16_mlp_act) {
                        self.kernels.encodeRmsNormToBf16(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                    } else {
                        try self.kernels.encodeRmsNorm(enc, sb, S.mlp_in, self.wBuf(L.mlp_norm), L.mlp_norm.off, sb, S.mlp_norm, @intCast(m_total), @intCast(H), cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();
                }
            }

            // Router (Wave 10 fused BF16-in TopK for m<=16 / BF16-in linear + TopK) + Wave 7/8/9 `*_v8` MoE
            try self.encodeRouter(enc, L, m_total, use_bf16_mlp_act);

            _ = self.encodeMoeBlock(enc, L, m_total, use_bf16_mlp_act, use_bf16_graph, false);
            enc.memoryBarrier();

            // Multi-token-per-slot mlp_sconv + Residual Add -> x_cur
            const mlp_sc_bsp = kernels_mod.ShortConvBatchedSpecParams{
                .num_slots = @intCast(num_slots),
                .channels = @intCast(H),
                .add_residual = 1,
                .save_per_token = 1,
                .sconv_slot_stride_elems = sconv_slot_stride_elems,
                .sconv_snap_slot_stride_elems = sconv_snap_slot_stride_elems,
            };
            enc.dispatchThreadsFast(
                sc_spec_batched,
                .{ H, num_slots, 1 },
                .{ @min(@as(u64, 64), H), 1, 1 },
                &.{
                    .{ .buffer = sb, .offset = S.moe_out, .index = 0 },
                    .{ .buffer = &self.sconv_buf, .offset = vc.mlp_sconv_off, .index = 1 },
                    .{ .buffer = self.wBuf(L.mlp_sconv_w), .offset = L.mlp_sconv_w.off, .index = 2 },
                    .{ .buffer = sb, .offset = S.residual, .index = 3 },
                    .{ .buffer = sb, .offset = x_cur, .index = 4 },
                    .{ .buffer = &self.sconv_snap_buf, .offset = vc.mlp_sconv_snap_off, .index = 5 },
                    .{ .buffer = &self.slot_meta_buf, .index = 6 },
                },
                &.{BytesBinding.fromValue(kernels_mod.ShortConvBatchedSpecParams, &mlp_sc_bsp, 7)},
            );
            enc.memoryBarrier();
        }

        // Final BlockAttnRes + Final RMSNorm (F32 final_h!) + Tap Capture + Single-Pass NAX Unembed Argmax
        const final_bar_p = kernels_mod.BlockAttnResMultiParams{
            .m = @intCast(m_total),
            .dim = @intCast(H),
            .block_stride_elems = @intCast(block_stride_elems),
            .num_blocks = @intCast(num_blocks),
            .has_partial = 1,
            .num_queries = 1,
            .fuse_rms_norm = 1,
            .norm_w_stride_elems = 0,
            .eps = cfg.rms_norm_eps,
        };
        if (use_bf16_graph) {
            self.kernels.encodeBlockAttnResidualMultiBf16In(enc, sb, S.blocks, sb, x_cur, self.wBuf(self.weights.final_query), self.weights.final_query.off, self.wBuf(self.weights.final_norm), self.weights.final_norm.off, sb, S.final_h, final_bar_p);
        } else {
            self.kernels.encodeBlockAttnResidualMulti(enc, sb, S.blocks, sb, x_cur, self.wBuf(self.weights.final_query), self.weights.final_query.off, self.wBuf(self.weights.final_norm), self.weights.final_norm.off, sb, S.final_h, final_bar_p);
        }
        enc.memoryBarrier();

        if (want_taps) {
            for (tap_ids, 0..) |tid, t_slot| {
                if (tid == total_visits) {
                    try self.kernels.encodeCopyF32(enc, sb, S.final_h, &self.taps_buf.?, t_slot * tap_stride_bytes, @intCast(m_total * H));
                }
            }
        }

        if (self.weights.hint8 != null) {
            self.encodeUnembedHint8(enc, S.final_h, m_total, unembed_mode);
        } else switch (unembed_mode) {
            .none => {},
            .greedy_argmax => {
                self.kernels.encodeUnembedArgmaxWithBf16Scratch(
                    enc,
                    sb,
                    S.final_h,
                    sb,
                    S.unembed_x_bf16,
                    &self.weights.trunk_buf,
                    self.weights.unembed_off,
                    sb,
                    S.unembed_partial_vals,
                    sb,
                    S.unembed_partial_ids,
                    sb,
                    S.unembed_partial_flags,
                    &self.argmax_ids_buf,
                    0,
                    &self.argmax_vals_buf,
                    0,
                    &self.argmax_flags_buf,
                    0,
                    @intCast(m_total),
                    @intCast(cfg.unpadded_vocab_size),
                    @intCast(H),
                    0,
                );
            },
            .logits => {
                try self.kernels.encodeLinear(
                    enc,
                    sb,
                    S.final_h,
                    &self.weights.trunk_buf,
                    self.weights.unembed_off,
                    null,
                    0,
                    null,
                    0,
                    &self.logits_buf,
                    0,
                    @intCast(m_total),
                    @intCast(cfg.unpadded_vocab_size),
                    @intCast(H),
                    cfg.final_logit_softcapping,
                );
            },
            .topk_sumexp => |tk| {
                try self.kernels.encodeLinear(
                    enc,
                    sb,
                    S.final_h,
                    &self.weights.trunk_buf,
                    self.weights.unembed_off,
                    null,
                    0,
                    null,
                    0,
                    &self.logits_buf,
                    0,
                    @intCast(m_total),
                    @intCast(cfg.unpadded_vocab_size),
                    @intCast(H),
                    cfg.final_logit_softcapping,
                );
                enc.memoryBarrier();
                self.kernels.encodeTopkSumexpRows(
                    enc,
                    &self.logits_buf,
                    0,
                    &self.topk_ids_buf,
                    0,
                    &self.topk_vals_buf,
                    0,
                    &self.topk_flags_buf,
                    0,
                    &self.topk_sum_exp_buf,
                    0,
                    @intCast(m_total),
                    @intCast(cfg.unpadded_vocab_size),
                    tk.top_k,
                    tk.inv_temp,
                );
            },
        }
    }

    /// Enforces `sum(1 + k_b) <= MAX_SPEC_BATCH_TOTAL_TOKENS` and `k_b <= MAX_SPEC_BATCH_SLOT_K`,
    /// trimming from the largest `k_b` so high-acceptance or Suffix slots borrow unused budget cleanly.
    fn clampBatchSpecDraftBudget(planned_k: []usize) void {
        const B = planned_k.len;
        if (B == 0 or B >= MAX_SPEC_BATCH_TOTAL_TOKENS) {
            for (planned_k) |*k| k.* = 0;
            return;
        }
        const budget = MAX_SPEC_BATCH_TOTAL_TOKENS - B;
        var sum: usize = 0;
        for (planned_k) |*k| {
            if (k.* > MAX_SPEC_BATCH_SLOT_K) k.* = MAX_SPEC_BATCH_SLOT_K;
            sum += k.*;
        }
        while (sum > budget) {
            var max_idx: usize = 0;
            var max_val: usize = 0;
            for (planned_k, 0..) |k, i| {
                if (k > max_val) {
                    max_val = k;
                    max_idx = i;
                }
            }
            if (max_val == 0) break;
            planned_k[max_idx] -= 1;
            sum -= 1;
        }
    }

    fn runReusableBatchSpecCb(
        self: *Inkling2Session,
        num_slots: usize,
        m_total: usize,
        max_pos: usize,
        capture_taps: bool,
        unembed_mode: UnembedMode,
    ) !void {
        const tk_k: u16 = switch (unembed_mode) {
            .topk_sumexp => |tk| @intCast(tk.top_k),
            else => 0,
        };
        const tk_inv_t: u32 = switch (unembed_mode) {
            .topk_sumexp => |tk| @bitCast(tk.inv_temp),
            else => 0,
        };
        const key = BatchSpecCbKey{
            .num_slots = @intCast(num_slots),
            .m_total = @intCast(m_total),
            .sliding_splits = chooseSplitK(@min(max_pos + 1, self.cfg.sliding_window_size)),
            .global_splits = chooseSplitK(max_pos + 1),
            .capture_taps = capture_taps,
            .unembed_tag = std.meta.activeTag(unembed_mode),
            .topk_k = tk_k,
            .inv_temp_bits = tk_inv_t,
        };
        self.verify_cb_tick += 1;
        const tick = self.verify_cb_tick;

        var hit_idx: ?usize = null;
        var victim_idx: usize = 0;
        var oldest_use: u64 = std.math.maxInt(u64);
        for (self.cached_batch_spec_cbs, 0..) |e, i| {
            if (e.key) |k| {
                if (k.eql(key) and e.cb != null) {
                    hit_idx = i;
                    break;
                }
                if (e.last_use < oldest_use) {
                    oldest_use = e.last_use;
                    victim_idx = i;
                }
            } else if (oldest_use != 0) {
                oldest_use = 0;
                victim_idx = i;
            }
        }

        if (hit_idx) |hi| {
            self.cached_batch_spec_cbs[hi].last_use = tick;
            _ = try self.cached_batch_spec_cbs[hi].cb.?.replayAndWait(null, "inkling2_batch_spec_replay");
            return;
        }

        if (self.cached_batch_spec_cbs[victim_idx].cb) |*old| old.deinit();
        self.cached_batch_spec_cbs[victim_idx] = .{};

        var rcb = try self.device.beginReusableCommandBuffer();
        errdefer rcb.deinit();
        var enc = try rcb.beginComputeEncoderConcurrent();
        try self.encodeBatchedSpecVerify(&enc, num_slots, m_total, max_pos, capture_taps, unembed_mode);
        enc.end();
        self.cached_batch_spec_cbs[victim_idx] = .{
            .key = key,
            .cb = rcb,
            .last_use = tick,
        };
        _ = try self.cached_batch_spec_cbs[victim_idx].cb.?.replayAndWait(null, "inkling2_batch_spec_replay");
    }

    /// Verify a batch of suffix or neural drafts together. Seven and eight streams
    /// need batched DFlash2 to amortize verification within the 16-row budget.
    fn tryStepBatchSpeculative(
        self: *Inkling2Session,
        active_slots: []const session_module.BatchSlotId,
        out_results: []session_module.BatchStepResult,
    ) !bool {
        const B = active_slots.len;
        if (B < 2 or B > MAX_SPEC_BATCH_SLOTS) return false;
        if (B > 6 and (self.dflash2 == null or !self.dflash2.?.supportsBatchedSlots())) return false;
        if (self.kernels.prepare_qr_heads_batched == null or
            self.kernels.kv_short_conv_prep_append_batched_spec == null or
            self.kernels.short_conv_seq_fused_batched_spec == null or
            (self.kernels.inkling2_sdpa_verify_gqa_splitk_batched == null and
                self.kernels.inkling2_sdpa_decode_gqa_splitk_batched == null))
        {
            return false;
        }

        const has_dspark_batch = comptime @hasDecl(DSparkSession, "draftBatchSlots");
        const BatchDraftSrc = enum { none, suffix, dspark, dflash2 };

        // Check uniform sampling compatibility across all B active slots (all greedy OR all stochastic same temp).
        var all_greedy = true;
        var all_stoch = true;
        var shared_temp: ?f32 = null;
        var batch_gpu_top_k: usize = 0;
        for (active_slots) |slot| {
            if (slot >= MAX_SPEC_BATCH_SLOTS or slot >= self.batch_slots_cap) return false;
            const st = &self.batch_slots[slot];
            if (!st.in_use or st.finished) return false;
            if (st.opts.sampling.hasPenalties()) return false;
            if (st.pos + 1 >= self.max_seq) return false;
            if (st.opts.sampling.mode == .greedy) {
                all_stoch = false;
            } else if (st.opts.sampling.mode == .stochastic and st.sampler != null and
                (st.opts.sampling.top_k == null or st.opts.sampling.top_k.? <= MAX_TOPK))
            {
                all_greedy = false;
                if (shared_temp) |t| {
                    if (t != st.opts.sampling.temperature) all_stoch = false;
                } else {
                    shared_temp = st.opts.sampling.temperature;
                }
                const slot_tk: usize = if (st.opts.sampling.top_k) |tk| @min(tk, MAX_TOPK) else MAX_TOPK;
                if (slot_tk > batch_gpu_top_k) batch_gpu_top_k = slot_tk;
            } else {
                return false;
            }
        }
        if (!all_greedy and !all_stoch) return false;

        // The shared budget trims these per-slot caps to at most 16 rows including anchors.
        const default_dspark_cap: usize = switch (B) {
            2 => 7,
            3 => 4,
            4 => 3,
            else => 2,
        };
        const fallback_dspark_k: usize = switch (B) {
            2 => 5,
            3 => 3,
            4 => 3,
            else => 2,
        };

        var can_neural: [MAX_SPEC_BATCH_SLOTS]bool = @splat(false);
        var slot0_uses_dflash2 = false;
        var any_neural_eligible = false;
        var draft_src: [MAX_SPEC_BATCH_SLOTS]BatchDraftSrc = @splat(.none);
        var planned_k: [MAX_SPEC_BATCH_SLOTS]usize = @splat(0);
        var suffix_toks_by_b: [MAX_SPEC_BATCH_SLOTS][MAX_SPEC_BATCH_SLOT_K]u32 = undefined;
        var any_planned_draft = false;

        for (active_slots, 0..) |slot, b| {
            const st = &self.batch_slots[slot];

            const slot_dflash2 = (slot < dflash2_mod.MAX_DFLASH2_SLOTS) and st.want_dflash2 and
                self.dflash2 != null and self.taps_buf != null and
                ((slot == 0) or self.dflash2.?.supportsBatchedSlots()) and
                self.slotDflash2LogicalCtxLen(slot) == st.pos;
            const slot_dspark = !slot_dflash2 and (slot < dspark_mod.MAX_DSPARK_SLOTS) and
                has_dspark_batch and st.want_dspark and self.dspark != null and self.taps_buf != null and
                self.slotDsparkLogicalCtxLen(slot) == st.pos;
            const slot_suffix = (st.opts.draft_mode == .suffix or st.opts.draft_mode == .auto) and
                (self.slotSuffix(slot) != null);
            if (!slot_dflash2 and !slot_dspark and !slot_suffix) return false;

            if (slot == 0 and slot_dflash2) slot0_uses_dflash2 = true;
            can_neural[b] = slot_dflash2 or slot_dspark;
            if (can_neural[b]) any_neural_eligible = true;

            const remaining = st.opts.max_new_tokens -| st.generated_tokens;
            const room = self.max_seq -| st.pos -| 1;
            const slot_room_k = @min(@min(remaining -| 1, room), MAX_SPEC_BATCH_SLOT_K);
            if (slot_room_k == 0) continue;

            const ds_cap = @min(slot_room_k, default_dspark_cap);
            const neural_k: usize = if (slot_dflash2 and ds_cap > 0)
                @min(self.dflash2.?.recommendedBatchDraftLenForSlot(slot, ds_cap, B), ds_cap)
            else if (slot_dspark and ds_cap > 0) blk: {
                if (comptime @hasDecl(DSparkSession, "recommendedBatchDraftLenForSlot")) {
                    break :blk @min(self.dspark.?.recommendedBatchDraftLenForSlot(slot, ds_cap, B), ds_cap);
                } else if (comptime @hasDecl(DSparkSession, "recommendedDraftLenForSlot")) {
                    break :blk @min(self.dspark.?.recommendedDraftLenForSlot(slot, ds_cap), ds_cap);
                } else {
                    break :blk @min(slot_room_k, fallback_dspark_k);
                }
            } else 0;

            // 0-ms CPU per-slot AdaptiveSuffixDrafter cascade before invoking GPU drafter!
            if (slot_suffix and slot_room_k >= 2) {
                const suf = self.slotSuffix(slot).?;
                const sp = if (slot_dflash2 and neural_k > 0)
                    proposeSuffixCascade(suf, slot_room_k, @floatCast(self.dflash2.?.expectedAcceptedForSlot(slot, neural_k)), all_stoch)
                else if (slot_dspark and neural_k > 0) blk: {
                    const ds_exp: f32 = if (comptime @hasDecl(DSparkSession, "expectedAcceptedForSlot"))
                        @floatCast(self.dspark.?.expectedAcceptedForSlot(slot, neural_k))
                    else if (slot == 0)
                        @floatCast(self.dspark.?.adaptive.expectedAccepted(neural_k))
                    else
                        @as(f32, @floatFromInt(neural_k)) * 0.45;
                    break :blk proposeSuffixCascade(suf, slot_room_k, ds_exp, all_stoch);
                } else suf.propose(slot_room_k);
                if (sp.shouldUse()) {
                    const sl = @min(sp.len, slot_room_k);
                    @memcpy(suffix_toks_by_b[b][0..sl], sp.slice()[0..sl]);
                    planned_k[b] = sl;
                    draft_src[b] = .suffix;
                    any_planned_draft = true;
                    continue;
                }
            }

            if (neural_k > 0) {
                planned_k[b] = neural_k;
                draft_src[b] = if (slot_dflash2) .dflash2 else .dspark;
                any_planned_draft = true;
            }
        }
        if (!any_planned_draft) return false;

        clampBatchSpecDraftBudget(planned_k[0..B]);

        var draft_len_by_b: [MAX_SPEC_BATCH_SLOTS]usize = @splat(0);
        var draft_toks_by_b: [MAX_SPEC_BATCH_SLOTS][dspark_mod.MAX_DRAFT_TOKENS]u32 = undefined;
        var sparse_dists_by_b: [MAX_SPEC_BATCH_SLOTS][dflash2_mod.MAX_DFLASH2_DRAFT_TOKENS]generation.speculative.SparseDraftDist = undefined;
        var has_sparse_by_b: [MAX_SPEC_BATCH_SLOTS]bool = @splat(false);
        var total_drafts: usize = 0;

        // Collect Suffix slots (0 GPU cost), batched DFlash2 slots (1 shared-weight CB!), and DSpark slots.
        var df_reqs: [dflash2_mod.MAX_DFLASH2_SLOTS]dflash2_mod.BatchDraftSlotReq = undefined;
        var df_req_to_b: [dflash2_mod.MAX_DFLASH2_SLOTS]usize = undefined;
        var n_df_reqs: usize = 0;

        var draft_reqs: [MAX_SPEC_BATCH_SLOTS]DSparkSession.BatchDraftSlotReq = undefined;
        var draft_req_to_b: [MAX_SPEC_BATCH_SLOTS]usize = undefined;
        var n_reqs: usize = 0;

        for (active_slots, 0..) |slot, b| {
            const pk = planned_k[b];
            if (pk == 0) {
                draft_src[b] = .none;
                continue;
            }
            if (draft_src[b] == .suffix) {
                @memcpy(draft_toks_by_b[b][0..pk], suffix_toks_by_b[b][0..pk]);
                draft_len_by_b[b] = pk;
                total_drafts += pk;
            } else if (draft_src[b] == .dflash2) {
                const st_b = &self.batch_slots[slot];
                const p_b = self.getSlotPendingDspark(slot);
                self.clearSlotPendingDspark(slot);
                df_reqs[n_df_reqs] = .{
                    .slot = slot,
                    .anchor_tok = st_b.next_tok,
                    .k = pk,
                    .ingest_row_off = p_b.row_off,
                    .ingest_m = p_b.m,
                    .ingest_start_pos = p_b.start_pos,
                    .sampling = if (all_stoch) st_b.opts.sampling else null,
                    .rng = if (all_stoch) &st_b.sampler.?.rng else null,
                };
                df_req_to_b[n_df_reqs] = b;
                n_df_reqs += 1;
            } else if (draft_src[b] == .dspark) {
                const p = self.getSlotPendingDspark(slot);
                self.clearSlotPendingDspark(slot);
                draft_reqs[n_reqs] = .{
                    .slot = slot,
                    .anchor_tok = self.batch_slots[slot].next_tok,
                    .k = pk,
                    .ingest_row_off = p.row_off,
                    .ingest_m = p.m,
                    .ingest_start_pos = p.start_pos,
                };
                draft_req_to_b[n_reqs] = b;
                n_reqs += 1;
            }
        }

        // Single-CB shared-weight multi-slot DFlash2 draft (reads 379 MB weights + 144 MB Q2-G64 ONCE across all B slots!)
        if (n_df_reqs > 0) {
            var df_out: [dflash2_mod.MAX_DFLASH2_SLOTS][dflash2_mod.MAX_DFLASH2_DRAFT_TOKENS]u32 = undefined;
            var df_lens: [dflash2_mod.MAX_DFLASH2_SLOTS]usize = @splat(0);
            var df_sparse: [dflash2_mod.MAX_DFLASH2_SLOTS][dflash2_mod.MAX_DFLASH2_DRAFT_TOKENS]generation.speculative.SparseDraftDist = undefined;
            try self.dflash2.?.draftBatchSlots(
                df_reqs[0..n_df_reqs],
                &self.taps_buf.?,
                self.scratch_chunk_cap,
                df_out[0..n_df_reqs],
                df_lens[0..n_df_reqs],
                if (all_stoch) df_sparse[0..n_df_reqs] else null,
            );
            for (0..n_df_reqs) |ri| {
                const b = df_req_to_b[ri];
                const dl = @min(df_lens[ri], planned_k[b]);
                draft_len_by_b[b] = dl;
                if (dl > 0) {
                    @memcpy(draft_toks_by_b[b][0..dl], df_out[ri][0..dl]);
                    if (all_stoch) {
                        @memcpy(sparse_dists_by_b[b][0..dl], df_sparse[ri][0..dl]);
                        has_sparse_by_b[b] = true;
                    }
                    total_drafts += dl;
                } else {
                    draft_src[b] = .none;
                }
            }
        }

        // Single-CB multi-slot DSpark draft ONLY when at least one slot needs DSpark (0 ms when DFlash2 covers all slots!).
        var batch_draft_ns: u64 = 0;
        if (n_reqs > 0) {
            if (comptime @hasDecl(DSparkSession, "draftBatchSlots")) {
                var draft_out: [MAX_SPEC_BATCH_SLOTS][dspark_mod.MAX_DRAFT_TOKENS]u32 = undefined;
                var draft_lens_req: [MAX_SPEC_BATCH_SLOTS]usize = @splat(0);
                const td0 = monotonicNs();
                try self.dspark.?.draftBatchSlots(
                    draft_reqs[0..n_reqs],
                    &self.taps_buf.?,
                    self.scratch_chunk_cap,
                    draft_out[0..n_reqs],
                    draft_lens_req[0..n_reqs],
                );
                batch_draft_ns = monotonicNs() -| td0;
                for (0..n_reqs) |ri| {
                    const b = draft_req_to_b[ri];
                    const dl = @min(draft_lens_req[ri], planned_k[b]);
                    draft_len_by_b[b] = dl;
                    if (dl > 0) {
                        @memcpy(draft_toks_by_b[b][0..dl], draft_out[ri][0..dl]);
                        total_drafts += dl;
                    } else {
                        draft_src[b] = .none;
                    }
                }
            }
        }
        if (total_drafts == 0) return false;

        // Pack all B slots contiguously into `tok_ids_buf`, `pos_buf`, `slot_ids_buf`, and `slot_meta_buf`.
        const tok_dst = try self.tok_ids_buf.asSliceMut(u32);
        const pos_dst = try self.pos_buf.asSliceMut(u32);
        const slot_dst = try self.slot_ids_buf.asSliceMut(u32);
        const meta_dst = try self.slot_meta_buf.asSliceMut(kernels_mod.BatchSpecSlotMeta);

        var verify_toks: [MAX_SPEC_BATCH_TOTAL_TOKENS]u32 = undefined;
        var tok_offsets: [MAX_SPEC_BATCH_SLOTS]usize = @splat(0);
        var tok_counts: [MAX_SPEC_BATCH_SLOTS]usize = @splat(0);
        var m_total: usize = 0;
        var max_pos: usize = 0;

        for (active_slots, 0..) |slot, b| {
            const st = &self.batch_slots[slot];
            const dl = draft_len_by_b[b];
            const cnt = 1 + dl;
            const rb = self.getSlotConvRollback(slot);
            self.setSlotConvRollback(slot, -1);

            tok_offsets[b] = m_total;
            tok_counts[b] = cnt;
            meta_dst[b] = .{
                .slot_id = @intCast(slot),
                .tok_offset = @intCast(m_total),
                .tok_count = @intCast(cnt),
                .restore_snap_idx = rb,
            };

            verify_toks[m_total] = st.next_tok;
            tok_dst[m_total] = st.next_tok;
            pos_dst[m_total] = @intCast(st.pos);
            slot_dst[m_total] = @intCast(slot);
            for (0..dl) |di| {
                const idx = m_total + 1 + di;
                verify_toks[idx] = draft_toks_by_b[b][di];
                tok_dst[idx] = draft_toks_by_b[b][di];
                pos_dst[idx] = @intCast(st.pos + 1 + di);
                slot_dst[idx] = @intCast(slot);
            }
            const end_pos = st.pos + cnt - 1;
            if (end_pos > max_pos) max_pos = end_pos;
            m_total += cnt;
        }
        std.debug.assert(m_total <= MAX_SPEC_BATCH_TOTAL_TOKENS);

        var max_slot_idx: usize = 0;
        for (active_slots) |slot| {
            if (slot > max_slot_idx) max_slot_idx = slot;
        }
        try self.ensureSconvSnapBuf(max_slot_idx + 1);
        try self.ensureKvCap(max_pos + 1);

        const verify_unembed: UnembedMode = if (all_greedy)
            .greedy_argmax
        else
            .{ .topk_sumexp = .{
                .top_k = @intCast(batch_gpu_top_k),
                .inv_temp = 1.0 / shared_temp.?,
            } };

        // Single-CB batched speculative verify (always reusable Metal 4 tape via async drafter flush!)
        const tv0 = monotonicNs();
        {
            var async_flush = try self.flushPendingDsparkAsync();
            defer if (async_flush) |*fc| {
                _ = fc.wait(null, "dspark_ingest_flush") catch {};
                fc.deinit();
            };
            try self.runReusableBatchSpecCb(B, m_total, max_pos, any_neural_eligible, verify_unembed);
        }
        const batch_verify_ns = monotonicNs() -| tv0;
        const per_slot_draft_ns: u64 = if (n_reqs > 0) batch_draft_ns / n_reqs else 0;

        const argmax_ids = if (all_greedy) (try self.argmax_ids_buf.asSliceConst(u32))[0..m_total] else &.{};
        const argmax_flags = if (all_greedy) (try self.argmax_flags_buf.asSliceConst(u32))[0..m_total] else &.{};
        const topk_ids_all: []u32 = if (all_stoch) (try self.topk_ids_buf.asSliceMut(u32))[0 .. m_total * batch_gpu_top_k] else &.{};
        const topk_vals_all: []f32 = if (all_stoch) (try self.topk_vals_buf.asSliceMut(f32))[0 .. m_total * batch_gpu_top_k] else &.{};
        const topk_flags_all = if (all_stoch) (try self.topk_flags_buf.asSliceConst(u32))[0..m_total] else &.{};
        const topk_sum_exp_all: []f32 = if (all_stoch) (try self.topk_sum_exp_buf.asSliceMut(f32))[0..m_total] else &.{};
        const all_logits: []f32 = if (all_stoch) (try self.logits_buf.asSliceMut(f32))[0 .. m_total * self.cfg.unpadded_vocab_size] else &.{};
        if (all_stoch) {
            suppressForbiddenTopkSumExpRows(
                all_logits,
                topk_ids_all,
                topk_vals_all,
                topk_sum_exp_all,
                batch_gpu_top_k,
                self.cfg.unpadded_vocab_size,
                m_total,
                1.0 / shared_temp.?,
            );
        }

        // Exact lossless per-slot verification (greedy or stochastic), rollback recording,
        // deferred tap handoff, per-slot adaptive outcome recording, and token emission.
        for (active_slots, 0..) |slot, b| {
            const st = &self.batch_slots[slot];
            const off = tok_offsets[b];
            const cnt = tok_counts[b];
            const dl = draft_len_by_b[b];
            const base_pos = st.pos;

            var accepted: usize = 0;
            var bonus_tok: u32 = 0;
            if (all_greedy) {
                if (dl > 0) {
                    const outcome = try verifyGreedyFromArgmax(
                        draft_toks_by_b[b][0..dl],
                        argmax_ids[off .. off + cnt],
                        argmax_flags[off .. off + cnt],
                    );
                    accepted = outcome.accepted_count;
                    bonus_tok = outcome.next_token;
                } else {
                    if ((argmax_flags[off] & 1) != 0) return error.NonFiniteLogits;
                    bonus_tok = argmax_ids[off];
                }
            } else {
                const sd_opt: ?[]const generation.speculative.SparseDraftDist = if (draft_src[b] == .dflash2 and has_sparse_by_b[b] and dl > 0)
                    sparse_dists_by_b[b][0..dl]
                else
                    null;
                const outcome = try generation.speculative.verifySparseStochasticFromTopKWithSumExpScratch(
                    self.allocator,
                    draft_toks_by_b[b][0..dl],
                    sd_opt,
                    topk_ids_all[off * batch_gpu_top_k .. (off + cnt) * batch_gpu_top_k],
                    topk_vals_all[off * batch_gpu_top_k .. (off + cnt) * batch_gpu_top_k],
                    topk_flags_all[off .. off + cnt],
                    topk_sum_exp_all[off .. off + cnt],
                    batch_gpu_top_k,
                    all_logits[off * self.cfg.unpadded_vocab_size .. (off + cnt) * self.cfg.unpadded_vocab_size],
                    self.cfg.unpadded_vocab_size,
                    st.opts.sampling,
                    &self.sparse_verify_scratch,
                    &st.sampler.?.rng,
                );
                accepted = outcome.accepted_count;
                bonus_tok = outcome.next_token;
            }

            var hit_stop = false;
            for (0..accepted) |ai| {
                const tok = draft_toks_by_b[b][ai];
                if (self.shouldStopSlotWithCount(tok, st, st.generated_tokens + ai)) {
                    accepted = ai;
                    hit_stop = true;
                    break;
                }
            }
            const max_emit = st.opts.max_new_tokens -| st.generated_tokens;
            if (accepted > max_emit) {
                accepted = max_emit;
                hit_stop = false;
            }

            if (dl > 0) {
                switch (draft_src[b]) {
                    .suffix => {
                        if (self.slotSuffix(slot)) |suf| suf.recordOutcome(dl, accepted);
                    },
                    .dflash2 => {
                        if (self.dflash2) |*df| df.recordBatchOutcomeForSlot(slot, dl, accepted);
                    },
                    .dspark => {
                        if (self.dspark) |*d| {
                            if (comptime @hasDecl(DSparkSession, "recordBatchOutcomeForSlot")) {
                                d.recordBatchOutcomeForSlot(slot, dl, accepted, per_slot_draft_ns, batch_verify_ns, B);
                            } else if (comptime @hasDecl(DSparkSession, "recordOutcomeForSlot")) {
                                d.recordOutcomeForSlot(slot, dl, accepted, per_slot_draft_ns, batch_verify_ns);
                            } else if (slot == 0) {
                                d.recordOutcome(dl, accepted, per_slot_draft_ns, batch_verify_ns);
                            }
                        }
                    },
                    .none => {},
                }
            }

            const kept_count = 1 + accepted;
            if (slot < MAX_SPEC_BATCH_SLOTS) {
                self.last_snap_base[slot] = 0;
                self.sconv_snap_parity[slot] = 1;
            }
            if (kept_count < cnt) {
                self.setSlotConvRollback(slot, @intCast(kept_count - 1));
            }
            st.pos = base_pos + kept_count;
            if (slot == 0) {
                self.pos = st.pos;
            }
            self.setSlotMaxWrittenPos(slot, st.pos);
            if (st.opts.use_prefix_cache) {
                self.appendSlotCachedTokens(slot, base_pos, verify_toks[off .. off + kept_count]);
            }

            var res = session_module.BatchStepResult{
                .spec_proposed = dl,
                .spec_accepted = accepted,
            };
            for (0..accepted) |ai| {
                const tok = draft_toks_by_b[b][ai];
                res.tokens[res.count] = tok;
                res.count += 1;
                st.generated_tokens += 1;
                if (self.slotSuffix(slot)) |suf| try suf.appendToken(tok);
            }

            if (can_neural[b]) {
                self.setSlotPendingDspark(slot, off, kept_count, base_pos);
            } else {
                self.clearSlotPendingDspark(slot);
            }

            if (hit_stop) {
                st.finished = true;
                res.finished_eos = true;
            } else if (st.generated_tokens >= st.opts.max_new_tokens or st.pos + 1 >= self.max_seq) {
                st.finished = true;
                res.finished_length = true;
            } else if (self.shouldStopSlot(bonus_tok, st)) {
                st.finished = true;
                res.finished_eos = true;
            } else {
                res.tokens[res.count] = bonus_tok;
                res.count += 1;
                st.generated_tokens += 1;
                st.next_tok = bonus_tok;
                if (self.slotSuffix(slot)) |suf| try suf.appendToken(bonus_tok);
                if (st.generated_tokens >= st.opts.max_new_tokens or st.pos + 1 >= self.max_seq) {
                    st.finished = true;
                    res.finished_length = true;
                }
            }

            if (st.opts.use_prefix_cache) {
                if (slot == 0) {
                    const lctx = if (slot0_uses_dflash2) self.dflash2LogicalCtxLen() else self.slotDsparkLogicalCtxLen(0);
                    self.cached_dspark_len = @min(lctx, self.pos);
                } else if (can_neural[b] and st.want_dflash2 and self.dflash2 != null) {
                    self.setSlotCachedDsparkLen(slot, @min(self.slotDflash2LogicalCtxLen(slot), st.pos));
                }
            }
            out_results[b] = res;
        }
        return true;
    }

    /// Executes 1 batched GPU decode step across `active_slots` (`1 <= B <= MAX_BATCH_SLOTS`),
    /// using batched speculative decode when eligible and falling back to
    /// 1-token/slot reusable Metal 4 CB tape otherwise.
    pub fn stepBatch(
        self: *Inkling2Session,
        active_slots: []const session_module.BatchSlotId,
        out_results: []session_module.BatchStepResult,
    ) !void {
        const m = active_slots.len;
        if (m == 0 or m > session_module.MAX_BATCH_SLOTS or out_results.len < m) return error.InvalidConfig;
        if (m == 1) {
            out_results[0] = try self.stepSingleSlotPlain(active_slots[0]);
            return;
        }

        if (m <= MAX_SPEC_BATCH_SLOTS) {
            if (try self.tryStepBatchSpeculative(active_slots, out_results)) {
                return;
            }
        }

        const has_batched_kernels = (self.kernels.prepare_qr_heads_batched != null and
            self.kernels.kv_short_conv_prep_append_batched != null and
            self.kernels.short_conv_seq_fused_batched != null and
            self.kernels.inkling2_sdpa_decode_gqa_splitk_batched != null);

        if (!has_batched_kernels) {
            for (active_slots, 0..) |slot, i| {
                out_results[i] = try self.stepSingleSlotPlain(slot);
            }
            return;
        }

        const tok_dst = try self.tok_ids_buf.asSliceMut(u32);
        const pos_dst = try self.pos_buf.asSliceMut(u32);
        const slot_dst = try self.slot_ids_buf.asSliceMut(u32);

        var max_pos: usize = 0;
        var all_greedy = true;
        var any_conv_rollback = false;
        for (active_slots, 0..) |slot, i| {
            if (slot >= self.batch_slots_cap or !self.batch_slots[slot].in_use) return error.InvalidConfig;
            const st = &self.batch_slots[slot];
            if (st.pos + 1 > self.max_seq) return error.ContextLengthExceeded;
            tok_dst[i] = st.next_tok;
            pos_dst[i] = @intCast(st.pos);
            slot_dst[i] = @intCast(slot);
            if (st.pos > max_pos) max_pos = st.pos;
            if (self.getSlotConvRollback(slot) >= 0) any_conv_rollback = true;
            if (st.opts.sampling.mode != .greedy or st.opts.sampling.hasPenalties()) all_greedy = false;
        }
        try self.ensureKvCap(max_pos + 1);

        // If any active slot transitioned from speculative partial-reject into plain batched decode,
        // flush its deferred ShortConv rollback before replaying the batched kernel tape.
        if (any_conv_rollback) {
            var fb_cmd = try self.device.beginCommandBuffer();
            defer fb_cmd.deinit();
            var fb_enc = try fb_cmd.beginComputeEncoderConcurrent();
            for (active_slots) |slot| {
                self.encodeFlushPendingConvRollbackForSlot(&fb_enc, slot);
            }
            fb_enc.end();
            _ = try fb_cmd.commitAndWait(null, "sconv_rollback_flush");
        }

        const unembed_mode: UnembedMode = if (all_greedy) .greedy_argmax else .logits;
        const batch_key = BatchCbKey{
            .m = @intCast(m),
            .sliding_splits = chooseSplitK(@min(max_pos + 1, self.cfg.sliding_window_size)),
            .global_splits = chooseSplitK(max_pos + 1),
            .unembed_tag = std.meta.activeTag(unembed_mode),
        };
        const batch_hit = if (self.cached_batch_key) |k|
            (k.m == batch_key.m and k.sliding_splits == batch_key.sliding_splits and
                k.global_splits == batch_key.global_splits and k.unembed_tag == batch_key.unembed_tag and
                self.cached_batch_cb != null)
        else
            false;

        if (!batch_hit) {
            if (self.cached_batch_cb) |*old| old.deinit();
            self.cached_batch_cb = null;
            self.cached_batch_key = null;

            var rcb = try self.device.beginReusableCommandBuffer();
            errdefer rcb.deinit();
            var enc = try rcb.beginComputeEncoderConcurrent();
            try self.encodeBatchedDecodeStep(&enc, m, max_pos, unembed_mode);
            enc.end();
            self.cached_batch_cb = rcb;
            self.cached_batch_key = batch_key;
        }
        _ = try self.cached_batch_cb.?.replayAndWait(null, "inkling2_batch_decode_replay");

        for (active_slots, 0..) |slot, i| {
            const st = &self.batch_slots[slot];
            const forwarded_tok = st.next_tok;
            const prev_pos = st.pos;
            st.pos += 1;
            self.clearSlotPendingDspark(slot);
            if (slot == 0) {
                self.pos = st.pos;
            }
            self.setSlotMaxWrittenPos(slot, st.pos);
            if (st.opts.use_prefix_cache) {
                const one = [1]u32{forwarded_tok};
                self.appendSlotCachedTokens(slot, prev_pos, &one);
            }
            if (self.slotCachedDsparkLen(slot) > 0) self.setSlotCachedDsparkLen(slot, 0);

            const tok: u32 = if (all_greedy)
                try self.readGpuArgmax(i)
            else blk: {
                const lrow = try self.logitsSliceMut(i);
                suppressForbiddenLogitsRow(lrow);
                break :blk try st.sampler.?.sampleFullWithScratch(self.allocator, lrow, &st.penalties, null, &self.samp_scratch);
            };

            out_results[i] = try self.finalizeSlotToken(slot, tok);
        }
    }

    fn finalizeSlotToken(self: *Inkling2Session, slot: session_module.BatchSlotId, tok: u32) !session_module.BatchStepResult {
        const st = &self.batch_slots[slot];
        if (self.shouldStopSlot(tok, st)) {
            st.finished = true;
            return .{ .count = 0, .finished_eos = true, .finished_length = false };
        }
        var res = session_module.BatchStepResult{ .count = 1 };
        res.tokens[0] = tok;
        st.next_tok = tok;
        st.generated_tokens += 1;
        if (st.opts.sampling.hasPenalties()) {
            try st.penalties.recordGeneratedToken(self.allocator, tok);
        }
        if (self.slotSuffix(slot)) |suf| {
            try suf.appendToken(tok);
        }
        if (st.generated_tokens >= st.opts.max_new_tokens or st.pos + 1 >= self.max_seq) {
            st.finished = true;
            res.finished_length = true;
        }
        return res;
    }

    fn stepSingleSlotPlain(self: *Inkling2Session, slot: session_module.BatchSlotId) !session_module.BatchStepResult {
        const st = &self.batch_slots[slot];
        if (st.finished or st.generated_tokens >= st.opts.max_new_tokens or st.pos + 1 >= self.max_seq) {
            st.finished = true;
            return .{ .count = 0, .finished_length = true };
        }
        const fast_greedy = (st.opts.sampling.mode == .greedy and !st.opts.sampling.hasPenalties());
        const can_spec_stochastic = (st.opts.sampling.mode == .stochastic and !st.opts.sampling.hasPenalties() and
            (st.opts.sampling.top_k == null or st.opts.sampling.top_k.? <= MAX_TOPK));
        const unembed_mode: UnembedMode = if (fast_greedy) .greedy_argmax else .logits;
        const forwarded_tok = st.next_tok;
        const single = [1]u32{forwarded_tok};

        if (slot == 0) {
            const want_dflash2 = st.want_dflash2 and self.dflash2 != null and self.dflash2LogicalCtxLen() == self.pos;
            const want_dspark = !want_dflash2 and st.want_dspark and self.dspark != null and self.dsparkLogicalCtxLen() == self.pos;
            const want_neural = want_dflash2 or want_dspark;
            if (want_dflash2) self.dflash2.?.setSamplingMode(!fast_greedy);
            if (want_dspark) self.dspark.?.setSamplingMode(!fast_greedy);
            const start_pos_plain = self.pos;
            const defer_tap = want_neural and (want_dflash2 or comptime @hasDecl(DSparkSession, "draftBlockFixedWithIngest"));
            const t0 = monotonicNs();
            try self.runForwardChunkInternal(&single, null, 1, unembed_mode, false, want_neural, want_neural and !defer_tap);
            const plain_ns = monotonicNs() -| t0;
            if (defer_tap) {
                self.setSlotPendingDspark(0, 0, 1, start_pos_plain);
            }
            if (want_dflash2 and (fast_greedy or can_spec_stochastic) and !self.last_forward_recorded_cold_cb) {
                self.dflash2.?.recordPlainStepNs(plain_ns);
            } else if (want_dspark and (fast_greedy or can_spec_stochastic) and !self.last_forward_recorded_cold_cb) {
                self.dspark.?.recordPlainStepNs(plain_ns);
            }
            st.pos = self.pos;
            if (st.opts.use_prefix_cache and self.cached_len + 1 == self.pos and self.pos <= self.max_seq) {
                self.cached_tokens[self.cached_len] = forwarded_tok;
                self.cached_len += 1;
                if (want_dflash2) {
                    self.cached_dspark_len = @min(self.dflash2LogicalCtxLen(), self.cached_len);
                } else if (want_dspark) {
                    self.cached_dspark_len = @min(self.dsparkLogicalCtxLen(), self.cached_len);
                }
            }
        } else {
            const want_slot_dflash2 = (slot < dflash2_mod.MAX_DFLASH2_SLOTS) and st.want_dflash2 and
                self.dflash2 != null and self.taps_buf != null and
                self.dflash2.?.supportsBatchedSlots() and
                self.slotDflash2LogicalCtxLen(slot) == st.pos;
            const want_slot_dspark = !want_slot_dflash2 and (slot < dspark_mod.MAX_DSPARK_SLOTS) and st.want_dspark and
                self.dspark != null and self.taps_buf != null and
                self.slotDsparkLogicalCtxLen(slot) == st.pos and
                comptime @hasDecl(DSparkSession, "encodeIngestTapsForSlot");
            const want_slot_neural = want_slot_dflash2 or want_slot_dspark;
            try self.ensureKvCap(st.pos + 1);
            if (want_slot_dflash2) try self.dflash2.?.ensureKvCap(st.pos + 1);
            if (want_slot_dspark) try self.dspark.?.ensureKvCap(st.pos + 1);
            const tok_dst = try self.tok_ids_buf.asSliceMut(u32);
            tok_dst[0] = forwarded_tok;
            const pos_dst = try self.pos_buf.asSliceMut(u32);
            pos_dst[0] = @intCast(st.pos);
            const t_plain0 = monotonicNs();
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoderConcurrent();
            if (want_slot_neural) {
                if (try self.encodeFlushAllPendingDsparkIngests(&enc)) {
                    enc.memoryBarrier();
                }
            } else {
                self.clearSlotPendingDspark(slot);
            }
            try self.encodeForwardChunk(&enc, 0, 0, false, 1, st.pos, 1, unembed_mode, false, want_slot_neural, slot, false, null);
            if (want_slot_dflash2) {
                enc.memoryBarrier();
                try self.dflash2.?.encodeIngestTapsForSlot(&enc, slot, &self.taps_buf.?, self.scratch_chunk_cap, 0, 1, st.pos);
                self.dflash2.?.setSlotCtxLen(slot, st.pos + 1);
            } else if (want_slot_dspark) {
                if (comptime @hasDecl(DSparkSession, "encodeIngestTapsForSlot")) {
                    enc.memoryBarrier();
                    try self.dspark.?.encodeIngestTapsForSlot(&enc, slot, &self.taps_buf.?, self.scratch_chunk_cap, 0, 1, st.pos);
                    self.dspark.?.setSlotCtxLen(slot, st.pos + 1);
                }
            }
            enc.end();
            _ = try cmd.commitAndWait(null, "inkling2_slot_decode");
            const plain_ns = monotonicNs() -| t_plain0;
            if (want_slot_dflash2 and (fast_greedy or can_spec_stochastic)) {
                self.dflash2.?.recordPlainStepNsForSlot(slot, plain_ns);
            } else if (want_slot_dspark and fast_greedy) {
                if (comptime @hasDecl(DSparkSession, "recordPlainStepNsForSlot")) {
                    self.dspark.?.recordPlainStepNsForSlot(slot, plain_ns);
                }
            }
            const prev_slot_pos = st.pos;
            st.pos += 1;
            self.setSlotMaxWrittenPos(slot, st.pos);
            if (st.opts.use_prefix_cache) {
                const one = [1]u32{forwarded_tok};
                self.appendSlotCachedTokens(slot, prev_slot_pos, &one);
                if (want_slot_dflash2) {
                    self.setSlotCachedDsparkLen(slot, @min(self.slotDflash2LogicalCtxLen(slot), st.pos));
                }
            }
        }

        const tok: u32 = if (fast_greedy)
            try self.readGpuArgmax(0)
        else blk: {
            const lrow = try self.logitsSliceMut(0);
            suppressForbiddenLogitsRow(lrow);
            break :blk try st.sampler.?.sampleFullWithScratch(self.allocator, lrow, &st.penalties, null, &self.samp_scratch);
        };

        return try self.finalizeSlotToken(slot, tok);
    }

    /// Executes 1 speculative decode step (Suffix cascade / DSpark) on `slot` when `B == 1`,
    /// yielding 1..32 tokens while allowing the server scheduler to admit newly arrived requests every ~15 ms.
    /// Supports both slot 0 (full Suffix+DSpark+prefix cache) and slots 1..3 (shared-weight DSpark tail).
    pub fn stepSlotSpeculative(self: *Inkling2Session, slot: session_module.BatchSlotId) !session_module.BatchStepResult {
        if (slot >= session_module.MAX_BATCH_SLOTS or !self.batch_slots[slot].in_use) return error.InvalidConfig;
        const st = &self.batch_slots[slot];
        if (st.finished or st.generated_tokens >= st.opts.max_new_tokens or st.pos + 1 >= self.max_seq) {
            st.finished = true;
            return .{ .count = 0, .finished_length = true };
        }
        if (slot != 0) {
            const slot_fast_greedy = (st.opts.sampling.mode == .greedy and !st.opts.sampling.hasPenalties());
            const slot_can_stoch = (st.opts.sampling.mode == .stochastic and !st.opts.sampling.hasPenalties() and
                st.sampler != null and (st.opts.sampling.top_k == null or st.opts.sampling.top_k.? <= MAX_TOPK));
            if (slot < MAX_SPEC_BATCH_SLOTS and (slot_fast_greedy or slot_can_stoch)) {
                const want_slot_dflash2 = (slot < dflash2_mod.MAX_DFLASH2_SLOTS) and st.want_dflash2 and
                    self.dflash2 != null and self.taps_buf != null and
                    self.dflash2.?.supportsBatchedSlots() and
                    self.slotDflash2LogicalCtxLen(slot) == st.pos;
                const want_slot_dspark = !want_slot_dflash2 and slot_fast_greedy and
                    (slot < dspark_mod.MAX_DSPARK_SLOTS) and
                    (comptime @hasDecl(DSparkSession, "draftBatchSlots")) and
                    st.want_dspark and self.dspark != null and self.taps_buf != null and
                    self.slotDsparkLogicalCtxLen(slot) == st.pos;
                const want_slot_neural = want_slot_dflash2 or want_slot_dspark;
                if (want_slot_dflash2) self.dflash2.?.setSamplingModeForSlot(slot, !slot_fast_greedy);
                const want_slot_suffix = (st.opts.draft_mode == .suffix or st.opts.draft_mode == .auto) and
                    (self.slotSuffix(slot) != null);
                const remaining = st.opts.max_new_tokens - st.generated_tokens;
                const room = self.max_seq - st.pos - 1;
                const max_k = @min(@min(remaining -| 1, room), MAX_VERIFY_TOKENS - 1);

                var slot_draft_buf: [MAX_VERIFY_TOKENS]u32 = undefined;
                var slot_sparse_buf: [dflash2_mod.MAX_DFLASH2_DRAFT_TOKENS]generation.speculative.SparseDraftDist = undefined;
                var slot_has_sparse = false;
                var draft_len: usize = 0;
                var slot_src: enum { none, suffix, dspark, dflash2 } = .none;
                var slot_draft_ns: u64 = 0;

                if (max_k >= 1) {
                    const ds_max_k = @min(max_k, dspark_mod.MAX_DRAFT_TOKENS);
                    const neural_k: usize = if (want_slot_dflash2 and ds_max_k > 0)
                        @min(self.dflash2.?.recommendedDraftLenForSlot(slot, ds_max_k), ds_max_k)
                    else if (want_slot_dspark and ds_max_k > 0) blk: {
                        if (comptime @hasDecl(DSparkSession, "recommendedDraftLenForSlot")) {
                            break :blk @min(self.dspark.?.recommendedDraftLenForSlot(slot, ds_max_k), ds_max_k);
                        } else {
                            break :blk @min(ds_max_k, 4);
                        }
                    } else 0;

                    if (want_slot_suffix and max_k >= 2) {
                        const suf = self.slotSuffix(slot).?;
                        const suf_cap = @min(max_k, MAX_SUFFIX_DRAFT_TOKENS);
                        const sp = if (want_slot_dflash2 and neural_k > 0)
                            proposeSuffixCascade(suf, suf_cap, @floatCast(self.dflash2.?.expectedAcceptedForSlot(slot, neural_k)), slot_can_stoch)
                        else if (want_slot_dspark and neural_k > 0) blk: {
                            const ds_exp: f32 = if (comptime @hasDecl(DSparkSession, "expectedAcceptedForSlot"))
                                @floatCast(self.dspark.?.expectedAcceptedForSlot(slot, neural_k))
                            else
                                @as(f32, @floatFromInt(neural_k)) * 0.45;
                            break :blk proposeSuffixCascade(suf, suf_cap, ds_exp, slot_can_stoch);
                        } else suf.propose(suf_cap);
                        if (sp.shouldUse()) {
                            draft_len = @min(sp.len, suf_cap);
                            @memcpy(slot_draft_buf[0..draft_len], sp.slice()[0..draft_len]);
                            slot_src = .suffix;
                        }
                    }

                    if (draft_len == 0 and want_slot_dflash2 and neural_k > 0) {
                        const p = self.getSlotPendingDspark(slot);
                        self.clearSlotPendingDspark(slot);
                        const reqs = [1]dflash2_mod.BatchDraftSlotReq{.{
                            .slot = slot,
                            .anchor_tok = st.next_tok,
                            .k = neural_k,
                            .ingest_row_off = p.row_off,
                            .ingest_m = p.m,
                            .ingest_start_pos = p.start_pos,
                            .sampling = if (slot_can_stoch) st.opts.sampling else null,
                            .rng = if (slot_can_stoch) &st.sampler.?.rng else null,
                        }};
                        var out_toks: [1][dflash2_mod.MAX_DFLASH2_DRAFT_TOKENS]u32 = undefined;
                        var out_lens = [1]usize{0};
                        var out_sp: [1][dflash2_mod.MAX_DFLASH2_DRAFT_TOKENS]generation.speculative.SparseDraftDist = undefined;
                        const td0 = monotonicNs();
                        try self.dflash2.?.draftBatchSlots(
                            &reqs,
                            &self.taps_buf.?,
                            self.scratch_chunk_cap,
                            &out_toks,
                            &out_lens,
                            if (slot_can_stoch) &out_sp else null,
                        );
                        slot_draft_ns = monotonicNs() -| td0;
                        draft_len = @min(out_lens[0], neural_k);
                        if (draft_len > 0) {
                            @memcpy(slot_draft_buf[0..draft_len], out_toks[0][0..draft_len]);
                            if (slot_can_stoch) {
                                @memcpy(slot_sparse_buf[0..draft_len], out_sp[0][0..draft_len]);
                                slot_has_sparse = true;
                            }
                            slot_src = .dflash2;
                        }
                    } else if (draft_len == 0 and want_slot_dspark and neural_k > 0) {
                        if (comptime @hasDecl(DSparkSession, "draftBatchSlots")) {
                            const p = self.getSlotPendingDspark(slot);
                            self.clearSlotPendingDspark(slot);
                            const reqs = [1]DSparkSession.BatchDraftSlotReq{.{
                                .slot = slot,
                                .anchor_tok = st.next_tok,
                                .k = neural_k,
                                .ingest_row_off = p.row_off,
                                .ingest_m = p.m,
                                .ingest_start_pos = p.start_pos,
                            }};
                            var out_toks: [1][dspark_mod.MAX_DRAFT_TOKENS]u32 = undefined;
                            var out_lens = [1]usize{0};
                            const td0 = monotonicNs();
                            try self.dspark.?.draftBatchSlots(&reqs, &self.taps_buf.?, self.scratch_chunk_cap, &out_toks, &out_lens);
                            slot_draft_ns = monotonicNs() -| td0;
                            draft_len = @min(out_lens[0], neural_k);
                            if (draft_len > 0) {
                                @memcpy(slot_draft_buf[0..draft_len], out_toks[0][0..draft_len]);
                                slot_src = .dspark;
                            }
                        }
                    }
                }

                if (draft_len > 0) {
                    var verify_toks: [MAX_VERIFY_TOKENS]u32 = undefined;
                    verify_toks[0] = st.next_tok;
                    @memcpy(verify_toks[1 .. 1 + draft_len], slot_draft_buf[0..draft_len]);
                    const m = 1 + draft_len;
                    const start_pos = st.pos;
                    try self.ensureSconvSnapBuf(@as(usize, slot) + 1);
                    try self.ensureKvCap(start_pos + m);

                    const tok_dst = try self.tok_ids_buf.asSliceMut(u32);
                    @memcpy(tok_dst[0..m], verify_toks[0..m]);
                    const pos_dst = try self.pos_buf.asSliceMut(u32);
                    pos_dst[0] = @intCast(start_pos);

                    const gpu_top_k: usize = if (slot_can_stoch)
                        (if (st.opts.sampling.top_k) |tk| @min(tk, MAX_TOPK) else MAX_TOPK)
                    else
                        0;
                    const slot_unembed: UnembedMode = if (slot_fast_greedy)
                        .greedy_argmax
                    else
                        .{ .topk_sumexp = .{ .top_k = @intCast(gpu_top_k), .inv_temp = 1.0 / st.opts.sampling.temperature } };

                    const tv0 = monotonicNs();
                    self.last_forward_recorded_cold_cb = false;
                    if (m >= 2 and m <= 16 and !self.batch_slots[slot].sconv_needs_zero) {
                        var async_flush = try self.flushPendingDsparkAsync();
                        defer if (async_flush) |*fc| {
                            _ = fc.wait(null, "dspark_ingest_flush") catch {};
                            fc.deinit();
                        };
                        try self.runReusableVerifyCb(m, start_pos, slot_unembed, want_slot_neural, slot);
                    } else {
                        if (slot < MAX_SPEC_BATCH_SLOTS) {
                            self.last_snap_base[slot] = 0;
                            self.sconv_snap_parity[slot] = 1;
                        }
                        var cmd = try self.device.beginCommandBuffer();
                        defer cmd.deinit();
                        var enc = try cmd.beginComputeEncoderConcurrent();
                        if (try self.encodeFlushAllPendingDsparkIngests(&enc)) {
                            enc.memoryBarrier();
                        }
                        try self.encodeForwardChunk(&enc, 0, 0, false, m, start_pos, m, slot_unembed, true, want_slot_neural, slot, false, null);
                        enc.end();
                        _ = try cmd.commitAndWait(null, "inkling2_slot_spec_verify");
                    }
                    const slot_verify_ns = monotonicNs() -| tv0;

                    const outcome = if (slot_fast_greedy) blk: {
                        const argmax_ids = (try self.argmax_ids_buf.asSliceConst(u32))[0..m];
                        const argmax_flags = (try self.argmax_flags_buf.asSliceConst(u32))[0..m];
                        break :blk try verifyGreedyFromArgmax(slot_draft_buf[0..draft_len], argmax_ids, argmax_flags);
                    } else blk: {
                        const topk_ids = (try self.topk_ids_buf.asSliceMut(u32))[0 .. m * gpu_top_k];
                        const topk_vals = (try self.topk_vals_buf.asSliceMut(f32))[0 .. m * gpu_top_k];
                        const topk_flags = (try self.topk_flags_buf.asSliceConst(u32))[0..m];
                        const topk_sum_exp = (try self.topk_sum_exp_buf.asSliceMut(f32))[0..m];
                        const all_logits = (try self.logits_buf.asSliceMut(f32))[0 .. m * self.cfg.unpadded_vocab_size];
                        suppressForbiddenTopkSumExpRows(
                            all_logits,
                            topk_ids,
                            topk_vals,
                            topk_sum_exp,
                            gpu_top_k,
                            self.cfg.unpadded_vocab_size,
                            m,
                            1.0 / st.opts.sampling.temperature,
                        );
                        const sd_opt: ?[]const generation.speculative.SparseDraftDist = if (slot_has_sparse)
                            slot_sparse_buf[0..draft_len]
                        else
                            null;
                        break :blk try generation.speculative.verifySparseStochasticFromTopKWithSumExpScratch(
                            self.allocator,
                            slot_draft_buf[0..draft_len],
                            sd_opt,
                            topk_ids,
                            topk_vals,
                            topk_flags,
                            topk_sum_exp,
                            gpu_top_k,
                            all_logits,
                            self.cfg.unpadded_vocab_size,
                            st.opts.sampling,
                            &self.sparse_verify_scratch,
                            &st.sampler.?.rng,
                        );
                    };

                    var accepted: usize = outcome.accepted_count;
                    var hit_stop = false;
                    for (0..outcome.accepted_count) |ai| {
                        if (self.shouldStopSlotWithCount(slot_draft_buf[ai], st, st.generated_tokens + ai)) {
                            accepted = ai;
                            hit_stop = true;
                            break;
                        }
                    }
                    const max_emit = st.opts.max_new_tokens -| st.generated_tokens;
                    if (accepted > max_emit) {
                        accepted = max_emit;
                        hit_stop = false;
                    }
                    const kept_count = 1 + accepted;
                    if (kept_count < m) {
                        self.setSlotConvRollback(slot, self.last_snap_base[slot] + @as(i32, @intCast(kept_count - 1)));
                    }
                    st.pos = start_pos + kept_count;
                    self.setSlotMaxWrittenPos(slot, st.pos);
                    if (st.opts.use_prefix_cache) {
                        self.appendSlotCachedTokens(slot, start_pos, verify_toks[0..kept_count]);
                    }
                    if (want_slot_neural) {
                        self.setSlotPendingDspark(slot, 0, kept_count, start_pos);
                        if (st.opts.use_prefix_cache and want_slot_dflash2) {
                            self.setSlotCachedDsparkLen(slot, @min(self.slotDflash2LogicalCtxLen(slot), st.pos));
                        }
                    }

                    switch (slot_src) {
                        .suffix => {
                            if (self.slotSuffix(slot)) |suf| suf.recordOutcome(draft_len, accepted);
                        },
                        .dflash2 => {
                            const rec_verify_ns: u64 = if (self.last_forward_recorded_cold_cb) 0 else slot_verify_ns;
                            self.dflash2.?.recordOutcomeForSlot(slot, draft_len, accepted, slot_draft_ns, rec_verify_ns);
                        },
                        .dspark => {
                            if (comptime @hasDecl(DSparkSession, "recordOutcomeForSlot")) {
                                const rec_verify_ns: u64 = if (self.last_forward_recorded_cold_cb) 0 else slot_verify_ns;
                                self.dspark.?.recordOutcomeForSlot(slot, draft_len, accepted, slot_draft_ns, rec_verify_ns);
                            }
                        },
                        .none => {},
                    }

                    var res = session_module.BatchStepResult{
                        .spec_proposed = draft_len,
                        .spec_accepted = accepted,
                    };
                    for (0..accepted) |ai| {
                        const tok = slot_draft_buf[ai];
                        res.tokens[res.count] = tok;
                        res.count += 1;
                        st.generated_tokens += 1;
                        if (self.slotSuffix(slot)) |suf| try suf.appendToken(tok);
                    }
                    if (hit_stop) {
                        st.finished = true;
                        res.finished_eos = true;
                        return res;
                    }
                    if (st.generated_tokens >= st.opts.max_new_tokens or st.pos + 1 >= self.max_seq) {
                        st.finished = true;
                        res.finished_length = true;
                        return res;
                    }
                    const bonus = outcome.next_token;
                    if (self.shouldStopSlot(bonus, st)) {
                        st.finished = true;
                        res.finished_eos = true;
                        return res;
                    }
                    res.tokens[res.count] = bonus;
                    res.count += 1;
                    st.generated_tokens += 1;
                    st.next_tok = bonus;
                    if (self.slotSuffix(slot)) |suf| try suf.appendToken(bonus);
                    if (st.generated_tokens >= st.opts.max_new_tokens or st.pos + 1 >= self.max_seq) {
                        st.finished = true;
                        res.finished_length = true;
                    }
                    return res;
                }
            }
            return try self.stepSingleSlotPlain(slot);
        }

        const opts = st.opts;
        const fast_greedy = (opts.sampling.mode == .greedy and !opts.sampling.hasPenalties());
        const can_spec_stochastic = (opts.sampling.mode == .stochastic and !opts.sampling.hasPenalties() and
            (opts.sampling.top_k == null or opts.sampling.top_k.? <= MAX_TOPK));
        const want_dflash2 = st.want_dflash2 and self.dflash2 != null and self.taps_buf != null and self.dflash2LogicalCtxLen() == self.pos;
        const want_dspark = !want_dflash2 and st.want_dspark and self.dspark != null and self.taps_buf != null and self.dsparkLogicalCtxLen() == self.pos;
        const want_neural = want_dflash2 or want_dspark;
        const want_suffix = (opts.draft_mode == .suffix or opts.draft_mode == .auto);
        if (want_dflash2) self.dflash2.?.setSamplingMode(!fast_greedy);
        if (want_dspark) self.dspark.?.setSamplingMode(!fast_greedy);

        const remaining = opts.max_new_tokens - st.generated_tokens;
        const room = self.max_seq - self.pos - 1;
        const max_k = @min(@min(remaining -| 1, room), MAX_VERIFY_TOKENS - 1);

        var draft_buf: [MAX_VERIFY_TOKENS]u32 = undefined;
        var sparse_dists_buf: [dflash2_mod.MAX_DFLASH2_DRAFT_TOKENS]generation.speculative.SparseDraftDist = undefined;
        var has_sparse_dists = false;
        var draft_len: usize = 0;
        var draft_source: enum { none, suffix, dspark, dflash2 } = .none;
        var dspark_draft_ns: u64 = 0;

        if ((fast_greedy or can_spec_stochastic) and max_k >= 1) {
            if (want_suffix and max_k >= 2) {
                const sp = if (want_dflash2)
                    proposeSuffixCascade(&self.suffix, @min(max_k, MAX_SUFFIX_DRAFT_TOKENS), @floatCast(self.dflash2.?.adaptive.expectedAccepted(self.dflash2.?.recommendedDraftLen(max_k))), can_spec_stochastic)
                else if (want_dspark)
                    proposeSuffixCascade(&self.suffix, @min(max_k, MAX_SUFFIX_DRAFT_TOKENS), @floatCast(self.dspark.?.adaptive.expectedAccepted(self.dspark.?.recommendedDraftLen(max_k))), can_spec_stochastic)
                else
                    self.suffix.propose(@min(max_k, MAX_SUFFIX_DRAFT_TOKENS));
                if (sp.shouldUse()) {
                    draft_len = @min(sp.len, @min(max_k, MAX_SUFFIX_DRAFT_TOKENS));
                    @memcpy(draft_buf[0..draft_len], sp.slice()[0..draft_len]);
                    draft_source = .suffix;
                }
            }
            if (draft_len == 0 and want_dflash2) {
                const df_k = self.dflash2.?.recommendedDraftLen(max_k);
                if (df_k > 0) {
                    const td0 = monotonicNs();
                    const p0 = self.getSlotPendingDspark(0);
                    self.clearSlotPendingDspark(0);
                    if (can_spec_stochastic) {
                        draft_len = try self.dflash2.?.draftBlockStochasticWithIngestRowOff(
                            st.next_tok,
                            draft_buf[0..df_k],
                            &self.taps_buf.?,
                            self.scratch_chunk_cap,
                            p0.row_off,
                            p0.m,
                            p0.start_pos,
                            opts.sampling,
                            &st.sampler.?.rng,
                            &sparse_dists_buf,
                        );
                        has_sparse_dists = (draft_len > 0);
                    } else {
                        draft_len = try self.dflash2.?.draftBlockFixedWithIngestRowOff(
                            st.next_tok,
                            draft_buf[0..df_k],
                            &self.taps_buf.?,
                            self.scratch_chunk_cap,
                            p0.row_off,
                            p0.m,
                            p0.start_pos,
                        );
                    }
                    dspark_draft_ns = monotonicNs() -| td0;
                    if (draft_len > 0) draft_source = .dflash2;
                }
            }
            if (draft_len == 0 and want_dspark) {
                const ds_k = self.dspark.?.recommendedDraftLen(max_k);
                if (ds_k > 0) {
                    const td0 = monotonicNs();
                    const p0 = self.getSlotPendingDspark(0);
                    if (p0.row_off != 0 and comptime @hasDecl(DSparkSession, "draftBatchSlots")) {
                        self.clearSlotPendingDspark(0);
                        const reqs = [1]DSparkSession.BatchDraftSlotReq{.{
                            .slot = 0,
                            .anchor_tok = st.next_tok,
                            .k = ds_k,
                            .ingest_row_off = p0.row_off,
                            .ingest_m = p0.m,
                            .ingest_start_pos = p0.start_pos,
                        }};
                        var out_toks: [1][dspark_mod.MAX_DRAFT_TOKENS]u32 = undefined;
                        var out_lens = [1]usize{0};
                        try self.dspark.?.draftBatchSlots(&reqs, &self.taps_buf.?, self.scratch_chunk_cap, &out_toks, &out_lens);
                        draft_len = @min(out_lens[0], ds_k);
                        @memcpy(draft_buf[0..draft_len], out_toks[0][0..draft_len]);
                    } else if (comptime @hasDecl(DSparkSession, "draftBlockFixedWithIngest")) {
                        self.clearSlotPendingDspark(0);
                        draft_len = try self.dspark.?.draftBlockFixedWithIngest(
                            st.next_tok,
                            draft_buf[0..ds_k],
                            &self.taps_buf.?,
                            self.scratch_chunk_cap,
                            p0.m,
                            p0.start_pos,
                        );
                    } else {
                        try self.flushAllPendingDsparkIngestsStandalone();
                        draft_len = try self.dspark.?.draftBlockFixed(st.next_tok, draft_buf[0..ds_k]);
                    }
                    dspark_draft_ns = monotonicNs() -| td0;
                    if (draft_len > 0) draft_source = .dspark;
                }
            }
        }

        if (draft_len == 0) {
            return try self.stepSingleSlotPlain(slot);
        }

        var verify_toks: [MAX_VERIFY_TOKENS]u32 = undefined;
        verify_toks[0] = st.next_tok;
        @memcpy(verify_toks[1 .. 1 + draft_len], draft_buf[0..draft_len]);
        const m = 1 + draft_len;

        const start_pos = self.pos;
        const gpu_top_k: usize = if (can_spec_stochastic)
            (if (opts.sampling.top_k) |tk| @min(tk, MAX_TOPK) else MAX_TOPK)
        else
            0;
        const verify_unembed: UnembedMode = if (fast_greedy)
            .greedy_argmax
        else
            .{ .topk_sumexp = .{ .top_k = @intCast(gpu_top_k), .inv_temp = 1.0 / opts.sampling.temperature } };

        const tv0 = monotonicNs();
        try self.runForwardChunkInternal(verify_toks[0..m], null, m, verify_unembed, true, want_neural, false);
        const verify_ns = monotonicNs() -| tv0;

        const outcome = if (fast_greedy) blk: {
            const argmax_ids = (try self.argmax_ids_buf.asSliceConst(u32))[0..m];
            const argmax_flags = (try self.argmax_flags_buf.asSliceConst(u32))[0..m];
            break :blk try verifyGreedyFromArgmax(draft_buf[0..draft_len], argmax_ids, argmax_flags);
        } else blk: {
            const topk_ids = (try self.topk_ids_buf.asSliceMut(u32))[0 .. m * gpu_top_k];
            const topk_vals = (try self.topk_vals_buf.asSliceMut(f32))[0 .. m * gpu_top_k];
            const topk_flags = (try self.topk_flags_buf.asSliceConst(u32))[0..m];
            const topk_sum_exp = (try self.topk_sum_exp_buf.asSliceMut(f32))[0..m];
            const all_logits = (try self.logits_buf.asSliceMut(f32))[0 .. m * self.cfg.unpadded_vocab_size];
            suppressForbiddenTopkSumExpRows(
                all_logits,
                topk_ids,
                topk_vals,
                topk_sum_exp,
                gpu_top_k,
                self.cfg.unpadded_vocab_size,
                m,
                1.0 / opts.sampling.temperature,
            );
            const sd_opt: ?[]const generation.speculative.SparseDraftDist = if (has_sparse_dists)
                sparse_dists_buf[0..draft_len]
            else
                null;
            break :blk try generation.speculative.verifySparseStochasticFromTopKWithSumExpScratch(
                self.allocator,
                draft_buf[0..draft_len],
                sd_opt,
                topk_ids,
                topk_vals,
                topk_flags,
                topk_sum_exp,
                gpu_top_k,
                all_logits,
                self.cfg.unpadded_vocab_size,
                opts.sampling,
                &self.sparse_verify_scratch,
                &st.sampler.?.rng,
            );
        };

        var accepted: usize = outcome.accepted_count;
        var hit_stop = false;
        for (0..outcome.accepted_count) |ai| {
            const tok = draft_buf[ai];
            if (self.shouldStop(tok, opts, st.generated_tokens + ai)) {
                accepted = ai;
                hit_stop = true;
                break;
            }
        }

        const kept_count = 1 + accepted;
        if (kept_count < m) {
            self.setSlotConvRollback(0, self.last_snap_base[0] + @as(i32, @intCast(kept_count - 1)));
            self.pos = start_pos + kept_count;
        }
        st.pos = self.pos;
        if (opts.use_prefix_cache and self.cached_len == start_pos and self.pos <= self.max_seq) {
            @memcpy(self.cached_tokens[start_pos .. start_pos + kept_count], verify_toks[0..kept_count]);
            self.cached_len = self.pos;
        }
        if (want_neural) {
            if (want_dflash2 or comptime @hasDecl(DSparkSession, "draftBlockFixedWithIngest")) {
                self.setSlotPendingDspark(0, 0, kept_count, start_pos);
            } else {
                try self.dspark.?.ingestTaps(&self.taps_buf.?, self.scratch_chunk_cap, kept_count, start_pos);
            }
            if (opts.use_prefix_cache) {
                const lctx = if (want_dflash2) self.dflash2LogicalCtxLen() else self.dsparkLogicalCtxLen();
                self.cached_dspark_len = @min(lctx, self.pos);
            }
        }

        switch (draft_source) {
            .dflash2 => {
                const rec_draft_ns: u64 = dspark_draft_ns;
                const rec_verify_ns: u64 = if (!self.last_forward_recorded_cold_cb) verify_ns else 0;
                self.dflash2.?.recordOutcome(draft_len, accepted, rec_draft_ns, rec_verify_ns);
            },
            .dspark => {
                const rec_draft_ns: u64 = dspark_draft_ns;
                const rec_verify_ns: u64 = if (!self.last_forward_recorded_cold_cb) verify_ns else 0;
                self.dspark.?.recordOutcome(draft_len, accepted, rec_draft_ns, rec_verify_ns);
            },
            .suffix => self.suffix.recordOutcome(draft_len, accepted),
            .none => {},
        }

        var res = session_module.BatchStepResult{
            .spec_proposed = draft_len,
            .spec_accepted = accepted,
        };
        for (0..accepted) |ai| {
            if (st.generated_tokens >= opts.max_new_tokens) {
                st.finished = true;
                res.finished_length = true;
                return res;
            }
            const tok = draft_buf[ai];
            res.tokens[res.count] = tok;
            res.count += 1;
            st.generated_tokens += 1;
            try self.suffix.appendToken(tok);
        }
        if (hit_stop) {
            st.finished = true;
            res.finished_eos = true;
            return res;
        }
        if (st.generated_tokens >= opts.max_new_tokens or self.pos + 1 >= self.max_seq) {
            st.finished = true;
            res.finished_length = true;
            return res;
        }

        const bonus = outcome.next_token;
        if (self.shouldStop(bonus, opts, st.generated_tokens)) {
            st.finished = true;
            res.finished_eos = true;
            return res;
        }
        res.tokens[res.count] = bonus;
        res.count += 1;
        st.generated_tokens += 1;
        st.next_tok = bonus;
        try self.suffix.appendToken(bonus);
        if (st.generated_tokens >= opts.max_new_tokens or self.pos + 1 >= self.max_seq) {
            st.finished = true;
            res.finished_length = true;
        }
        return res;
    }
};

test "session: nextPrefillChunkLen scales to 4096/8192 and tail-checkpoints <=128 tok" {
    // Short / <1024 prompts never split
    try std.testing.expectEqual(@as(usize, 68), Inkling2Session.nextPrefillChunkLen(68, 256, 68, true));
    try std.testing.expectEqual(@as(usize, 285), Inkling2Session.nextPrefillChunkLen(285, 1024, 285, true));
    try std.testing.expectEqual(@as(usize, 499), Inkling2Session.nextPrefillChunkLen(499, 1024, 499, true));

    // Exact 2048 / 4096 / 8192 prompts run full chunks with zero extra boundaries
    try std.testing.expectEqual(@as(usize, 2048), Inkling2Session.nextPrefillChunkLen(2048, 2048, 2048, true));
    try std.testing.expectEqual(@as(usize, 4096), Inkling2Session.nextPrefillChunkLen(4096, 4096, 4096, true));
    try std.testing.expectEqual(@as(usize, 4096), Inkling2Session.nextPrefillChunkLen(4096, 8192, 4096, true));
    try std.testing.expectEqual(@as(usize, 8192), Inkling2Session.nextPrefillChunkLen(8192, 8192, 8192, true));

    // 8700-tok prompt at chunk_cap=8192: 8192, 384 (8576, -124), 124 (8700) -> only 3 chunks!
    {
        var pos: usize = 0;
        const exp8700 = [_]usize{ 8192, 8576, 8700 };
        var idx: usize = 0;
        while (pos < 8700) {
            const clen = Inkling2Session.nextPrefillChunkLen(8700 - pos, 8192, 8700, true);
            pos += clen;
            try std.testing.expectEqual(exp8700[idx], pos);
            idx += 1;
        }
        try std.testing.expectEqual(exp8700.len, idx);
    }

    // 9921-tok prompt at chunk_cap=8192: 8192, 9728 (-193), 9856 (-65), 9921 -> only 4 chunks!
    {
        var pos: usize = 0;
        const expected = [_]usize{ 8192, 9728, 9856, 9921 };
        var idx: usize = 0;
        while (pos < 9921) {
            const clen = Inkling2Session.nextPrefillChunkLen(9921 - pos, 8192, 9921, true);
            pos += clen;
            try std.testing.expectEqual(expected[idx], pos);
            idx += 1;
        }
        try std.testing.expectEqual(expected.len, idx);
    }
}

test "session: ScratchLayout allocates MAX_VERIFY_TOKENS unembed partials and halves 8192 BF16 arena" {
    const cfg = Inkling2Config{};
    const s256 = ScratchLayout.plan(cfg, INITIAL_BATCH_CHUNK, false, false);
    const s4096 = ScratchLayout.plan(cfg, LARGE_BATCH_CHUNK, false, false);
    const s8192 = ScratchLayout.plan(cfg, MAX_BATCH_CHUNK, false, false);
    const s8192_bf16 = ScratchLayout.plan(cfg, MAX_BATCH_CHUNK, true, false);
    const unembed_tgs = (cfg.unpadded_vocab_size + 63) / 64;
    try std.testing.expect(s256.unembed_partial_ids - s256.unembed_partial_vals >= MAX_VERIFY_TOKENS * unembed_tgs * 4);
    try std.testing.expect(s256.unembed_partial_flags - s256.unembed_partial_ids >= MAX_VERIFY_TOKENS * unembed_tgs * 4);
    try std.testing.expect(s256.unembed_x_bf16 >= s256.unembed_partial_flags + MAX_VERIFY_TOKENS * unembed_tgs * 4);
    try std.testing.expect(s256.moe_indirect_w2 - s256.moe_indirect_w13 >= 32);
    try std.testing.expect(s256.moe_down_out - s256.moe_indirect_w2 >= 32);
    try std.testing.expect(s4096.total_bytes > s256.total_bytes);
    try std.testing.expect(s8192.total_bytes > s4096.total_bytes);
    try std.testing.expect(s8192_bf16.bf16_arena);
    try std.testing.expect(s8192_bf16.total_bytes * 100 < s8192.total_bytes * 55);
}

test "Inkling HINT8 non-NAX QKV scratch keeps full FP32 rows disjoint across resizes" {
    const cfg = Inkling2Config{};
    const h = cfg.hidden_size;
    var scratch = ScratchLayout.plan(cfg, INITIAL_BATCH_CHUNK, false, true);
    for ([_]usize{ INITIAL_BATCH_CHUNK, LARGE_BATCH_CHUNK, MAX_BATCH_CHUNK, 17 }) |m| {
        scratch = scratch.resized(cfg, m);
        try std.testing.expect(scratch.hint8_act_1 - scratch.hint8_act_0 >= m * @max(h, cfg.qDim()) * 4);
        try std.testing.expect(scratch.hint8_act_2 - scratch.hint8_act_1 >= m * h * 4);
        try std.testing.expect(scratch.hint8_act_scales - scratch.hint8_act_2 >= m * h * 4);
        try std.testing.expect(scratch.total_bytes >= scratch.hint8_act_scales + 3 * scratch.hint8_scale_stride);
    }
}

test "session: Wave 7/8 batched spec constants and adaptive budget clamping fit single-pass NAX verify" {
    try std.testing.expectEqual(@as(usize, 8), MAX_SPEC_BATCH_SLOTS);
    try std.testing.expectEqual(MAX_SPEC_BATCH_SLOTS, dflash2_mod.MAX_DFLASH2_SLOTS);
    try std.testing.expect(MAX_SPEC_BATCH_TOTAL_TOKENS <= dflash2_mod.MAX_DFLASH2_BATCH_DRAFT_ROWS);
    try std.testing.expectEqual(@as(usize, 16), MAX_SPEC_BATCH_TOTAL_TOKENS);
    try std.testing.expectEqual(@as(usize, 7), MAX_SPEC_BATCH_SLOT_K);
    try std.testing.expect(MAX_SPEC_BATCH_SLOTS <= MAX_BATCH_SLOTS);
    try std.testing.expect(MAX_VERIFY_TOKENS >= MAX_SPEC_BATCH_TOTAL_TOKENS);

    // B=2: K=5,5 -> m_total=12 fits untouched; K=7,7 -> m_total=16 fits untouched
    var b2 = [_]usize{ 5, 5 };
    Inkling2Session.clampBatchSpecDraftBudget(&b2);
    try std.testing.expectEqualSlices(usize, &.{ 5, 5 }, &b2);

    // B=4: one Suffix slot proposes 7 while 3 DSpark slots propose 3 -> trims to total 12 (m_total=16)
    var b4 = [_]usize{ 7, 3, 3, 3 };
    Inkling2Session.clampBatchSpecDraftBudget(&b4);
    try std.testing.expectEqual(@as(usize, 12), b4[0] + b4[1] + b4[2] + b4[3]);
    for (b4) |k| try std.testing.expect(k <= MAX_SPEC_BATCH_SLOT_K);

    // B=3: K=5,5,5 -> trims fairly to total 13 (m_total=16)
    var b3 = [_]usize{ 5, 5, 5 };
    Inkling2Session.clampBatchSpecDraftBudget(&b3);
    try std.testing.expectEqual(@as(usize, 13), b3[0] + b3[1] + b3[2]);

    // B=6: K=2x6 -> trims fairly to total 10 (m_total=16)
    var b6 = [_]usize{ 2, 2, 2, 2, 2, 2 };
    Inkling2Session.clampBatchSpecDraftBudget(&b6);
    try std.testing.expectEqual(@as(usize, 10), b6[0] + b6[1] + b6[2] + b6[3] + b6[4] + b6[5]);

    var b7: [7]usize = @splat(2);
    Inkling2Session.clampBatchSpecDraftBudget(&b7);
    try std.testing.expectEqualSlices(usize, &.{ 1, 1, 1, 1, 1, 2, 2 }, &b7);
    var b8: [8]usize = @splat(2);
    Inkling2Session.clampBatchSpecDraftBudget(&b8);
    try std.testing.expectEqualSlices(usize, &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &b8);
}

test "session: sliding_cap ring buffer chunk clamp preserves 8192 chunk-0 and zero wrap collision" {
    try std.testing.expectEqual(@as(usize, 8192), Inkling2Session.computeEffectiveChunkCap(0, 8192, 16384, 8192, 7168));
    try std.testing.expectEqual(@as(usize, 7168), Inkling2Session.computeEffectiveChunkCap(8192, 8192, 16384, 8192, 7168));
    try std.testing.expectEqual(@as(usize, 4096), Inkling2Session.computeEffectiveChunkCap(8192, 4096, 16384, 8192, 7168));

    // Tight 2048 sliding_cap (`2 * 1024`) clamps chunk 0 to 2048 and subsequent chunks to 1024 slack.
    try std.testing.expectEqual(@as(usize, 2048), Inkling2Session.computeEffectiveChunkCap(0, 8192, 8192, 2048, 1024));
    try std.testing.expectEqual(@as(usize, 1024), Inkling2Session.computeEffectiveChunkCap(2048, 8192, 8192, 2048, 1024));
    try std.testing.expectEqual(@as(usize, 512), Inkling2Session.computeEffectiveChunkCap(2048, 512, 8192, 2048, 1024));

    // 4096 sliding_cap (`4 * 1024` on >=24 GiB Macs) runs 2k..4k prompts in 1 chunk and keeps 3072 slack.
    try std.testing.expectEqual(@as(usize, 4096), Inkling2Session.computeEffectiveChunkCap(0, 8192, 8192, 4096, 3072));
    try std.testing.expectEqual(@as(usize, 3072), Inkling2Session.computeEffectiveChunkCap(4096, 8192, 8192, 4096, 3072));
    try std.testing.expectEqual(@as(usize, 2048), Inkling2Session.computeEffectiveChunkCap(4096, 2048, 8192, 4096, 3072));

    // When sliding_cap >= max_seq, no wrap-around can occur so chunk_cap passes through untouched.
    try std.testing.expectEqual(@as(usize, 8192), Inkling2Session.computeEffectiveChunkCap(1024, 8192, 8192, 8192, 7168));
}

test "session: Wave 10 in-pass ShortConv checkpoints eliminate tail-splitting while preserving <=128-tok granularity" {
    // 2024, 4071, 7636 run in 1 single chunk; 8773 and 9921 run in 2 chunks (ZERO tail-splitting!)
    try std.testing.expectEqual(@as(usize, 2024), Inkling2Session.nextPrefillChunkLenForMode(2024, 8192, 2024, true, true));
    try std.testing.expectEqual(@as(usize, 4071), Inkling2Session.nextPrefillChunkLenForMode(4071, 8192, 4071, true, true));
    try std.testing.expectEqual(@as(usize, 7636), Inkling2Session.nextPrefillChunkLenForMode(7636, 8192, 7636, true, true));

    // 9921 -> 8192 + 1729 (2 chunks instead of 4!) with dense tail-128 checkpoints covering 9728 & 9856!
    {
        var pos: usize = 0;
        var chunks: usize = 0;
        var total_ckpts: usize = 0;
        var has_9728 = false;
        var has_9856 = false;
        while (pos < 9921) {
            const clen = Inkling2Session.nextPrefillChunkLenForMode(9921 - pos, 8192, 9921, true, true);
            const is_last = (pos + clen == 9921);
            var tcs: [MAX_PREFIX_CHECKPOINTS]u32 = @splat(0);
            const n = Inkling2Session.planInPassCheckpoints(pos, clen, 9921, is_last, &tcs);
            try std.testing.expect(n > 0);
            var prev: u32 = 0;
            for (0..n) |i| {
                try std.testing.expect(tcs[i] >= 3);
                try std.testing.expect(tcs[i] < clen);
                try std.testing.expect(tcs[i] > prev);
                prev = tcs[i];
                const abs_p = pos + tcs[i];
                if (abs_p == 9728) has_9728 = true;
                if (abs_p == 9856) has_9856 = true;
            }
            total_ckpts += n + 1; // +1 for end-of-chunk blit
            pos += clen;
            chunks += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), chunks);
        try std.testing.expect(total_ckpts <= MAX_PREFIX_CHECKPOINTS);
        try std.testing.expect(has_9728);
        try std.testing.expect(has_9856);
    }

    // 2024 single chunk covers 1792 & 1920 within <=128 tokens of end, all strictly inside (2, 2024)
    {
        var tcs: [MAX_PREFIX_CHECKPOINTS]u32 = @splat(0);
        const n = Inkling2Session.planInPassCheckpoints(0, 2024, 2024, true, &tcs);
        try std.testing.expect(n >= 4 and n <= 12);
        var has_1792 = false;
        var has_1920 = false;
        for (0..n) |i| {
            if (tcs[i] == 1792) has_1792 = true;
            if (tcs[i] == 1920) has_1920 = true;
        }
        try std.testing.expect(has_1792);
        try std.testing.expect(has_1920);
    }

    // Bit-exact ShortConv state parity check: single-chunk x[k-3..k-1] == multi-chunk state after k tokens
    var seq: [2024]u16 = undefined;
    for (0..seq.len) |i| {
        const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 251)) - 125)) * 0.03125;
        seq[i] = core.Bf16.fromF32(f).bits;
    }
    var state = [3]f32{ 0.0, 0.0, 0.0 };
    var tcs: [MAX_PREFIX_CHECKPOINTS]u32 = @splat(0);
    const n = Inkling2Session.planInPassCheckpoints(0, seq.len, seq.len, true, &tcs);
    var next_ck: usize = 0;
    for (0..seq.len) |t| {
        const x_cur = (core.Bf16{ .bits = seq[t] }).toF32();
        state[0] = state[1];
        state[1] = state[2];
        state[2] = x_cur;
        if (next_ck < n and t + 1 == tcs[next_ck]) {
            const k = tcs[next_ck];
            try std.testing.expectEqual(state[0], (core.Bf16{ .bits = seq[k - 3] }).toF32());
            try std.testing.expectEqual(state[1], (core.Bf16{ .bits = seq[k - 2] }).toF32());
            try std.testing.expectEqual(state[2], (core.Bf16{ .bits = seq[k - 1] }).toF32());
            next_ck += 1;
        }
    }
    try std.testing.expectEqual(n, next_ck);

    // Multimodal prompt < 1024 tokens (e.g. 676 image tokens at [14..690), total 700):
    // must emit exact image-block boundary checkpoints at 690, 691, and 693!
    {
        var mm_toks: [700]u32 = @splat(10);
        const img_id: u32 = 200054;
        for (14..690) |idx| mm_toks[idx] = img_id;
        var mm_tcs: [MAX_PREFIX_CHECKPOINTS]u32 = @splat(0);
        const mm_n = Inkling2Session.planInPassCheckpointsWithImages(0, &mm_toks, mm_toks.len, true, img_id, true, &mm_tcs);
        try std.testing.expectEqual(@as(usize, 3), mm_n);
        try std.testing.expectEqualSlices(u32, &.{ 690, 691, 693 }, mm_tcs[0..mm_n]);
    }
}

test "session: BF16 graph guards for decode and short prefill require the matching attention, conv and MoE kernels" {
    const cfg = Inkling2Config{};
    const s256 = ScratchLayout.plan(cfg, INITIAL_BATCH_CHUNK, true, false);
    const max_pairs = 63 * cfg.num_experts_per_tok;
    try std.testing.expect(s256.moe_indirect_w13 - s256.moe_chunk_meta_hi >= max_pairs / 9 * @sizeOf(kernels_mod.MoeChunkMeta));
    try std.testing.expect(s256.moe_chunk_meta_hi - s256.moe_chunk_meta >= max_pairs * @sizeOf(kernels_mod.MoeChunkMeta));

    var layers = [_]weights_mod.LayerOffsets{undefined};
    layers[0].w13.format = .nvfp4;
    var weights: Inkling2MetalWeights = undefined;
    weights.layers = &layers;
    weights.embed_is_a8g64 = false;

    var klib: Inkling2KernelLib = undefined;
    const dummy_pipe: metal.Pipeline = std.mem.zeroes(metal.Pipeline);
    klib.embed_lookup_rms_norm_bf16out = dummy_pipe;
    klib.rms_norm_bf16_io = dummy_pipe;
    klib.copy_bf16 = dummy_pipe;
    klib.copy_bf16_to_f32 = dummy_pipe;
    klib.block_attn_residual_multi_bf16_io = dummy_pipe;
    klib.block_attn_residual_multi_bf16in = dummy_pipe;
    klib.message_gate_prep_down_bf16in = dummy_pipe;
    klib.message_gate_prep_down_smallm_bf16in = dummy_pipe;
    klib.message_gate_combine_nax_bf16_io = dummy_pipe;
    klib.moe_weighted_reduce_bf16_io = dummy_pipe;
    klib.bf16_gemv_multi_bf16_io = dummy_pipe;
    klib.bf16_gemv_fused4_multi_bf16_io = dummy_pipe;
    klib.bf16_gemv_smalln_m16_bf16in = dummy_pipe;
    klib.prepare_qr_heads_posbuf_bf16_io = dummy_pipe;
    klib.kv_short_conv_prep_append_bf16in = dummy_pipe;
    klib.short_conv_seq_fused_bf16_io = dummy_pipe;
    klib.inkling2_sdpa_decode_gqa_splitk_bf16_io = dummy_pipe;
    klib.inkling2_sdpa_splitk_combine_bf16_io = dummy_pipe;
    klib.nvfp4_moe_gate_up_swiglu_bf16in = null;
    klib.nvfp4_moe_down_combine_bf16out = null;
    klib.mxfp8_moe_gate_up_swiglu_bf16in = null;
    klib.mxfp8_moe_down_combine_bf16out = null;

    // Pre-merge (without Wave 11 m=1 BF16 MoE PSOs): cleanly falls back to F32 for m=1.
    try std.testing.expect(!Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 0));
    try std.testing.expect(!Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 1));

    // Once all 4 Wave 11 m=1 BF16 MoE PSOs are present: enables end-to-end BF16 graph at m=1!
    klib.nvfp4_moe_gate_up_swiglu_bf16in = dummy_pipe;
    klib.nvfp4_moe_down_combine_bf16out = dummy_pipe;
    klib.mxfp8_moe_gate_up_swiglu_bf16in = dummy_pipe;
    try std.testing.expect(!Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 1));
    klib.mxfp8_moe_down_combine_bf16out = dummy_pipe;
    try std.testing.expect(Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 1));

    klib.bf16_gemm_fused4_bf16_io = dummy_pipe;
    klib.bf16_gemm_bf16_io = dummy_pipe;
    klib.bf16_gemm_bf16_in = dummy_pipe;
    klib.inkling2_sdpa_verify_gqa_splitk_bf16_io = dummy_pipe;
    klib.inkling2_sdpa_prefill_flash_bf16_io = null;
    klib.inkling2_sdpa_prefill_flash_gqa_bf16_io = dummy_pipe;
    klib.kv_short_conv_prep_append_prefill_bf16in = dummy_pipe;
    klib.short_conv_seq_prefill_bf16_io = null;
    klib.moe_group_tokens_v8 = dummy_pipe;
    klib.nvfp4_moe_grouped_w13_v8_bf16in = dummy_pipe;
    klib.nvfp4_moe_grouped_w2_v8_bf16out = dummy_pipe;
    klib.mxfp8_moe_grouped_w13_v8_bf16in = dummy_pipe;
    klib.mxfp8_moe_grouped_w2_v8_bf16out = dummy_pipe;
    try std.testing.expect(Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 16));
    klib.inkling2_sdpa_verify_gqa_splitk_bf16_io = null;
    try std.testing.expect(!Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 16));
    try std.testing.expect(!Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 17));
    klib.inkling2_sdpa_prefill_flash_bf16_io = dummy_pipe;
    try std.testing.expect(Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 17));
    try std.testing.expect(Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 31));
    try std.testing.expect(!Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 32));
    klib.short_conv_seq_prefill_bf16_io = dummy_pipe;
    try std.testing.expect(Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 32));
    try std.testing.expect(Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 63));
    klib.nvfp4_moe_grouped_w2_v8_bf16out = null;
    try std.testing.expect(!Inkling2Session.canUseBf16GraphForwardFor(cfg, &klib, &weights, 17));
}
