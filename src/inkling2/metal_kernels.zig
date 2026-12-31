const std = @import("std");
const metal = @import("../metal/mod.zig");
const core = @import("../core/mod.zig");
const hint8_mod = @import("hint8.zig");
const OutputTokenMask = @import("config.zig").OutputTokenMask;

const Device = metal.Device;
const Buffer = metal.Buffer;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BufferBinding = metal.BufferBinding;
const BytesBinding = metal.BytesBinding;
const MetalError = core.MetalError;

pub const INKLING2_METALLIB_BYTES: []const u8 = @embedFile("inkling2_metallib");

pub const LinearParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32 = 0,
    add_residual: u32 = 0,
    softcap: f32 = 0.0,
};

pub const LinearFused4Params = extern struct {
    m: u32,
    k: u32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
};

pub const UnembedArgmaxParams = extern struct {
    m: u32,
    vocab_size: u32,
    k: u32,
    num_tgs_per_row: u32,
    out_tok_offset: u32 = 0,
    mask: OutputTokenMask = .{},
};

pub const QuantQ4Params = extern struct {
    rows: u32,
    k: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const PadBf16Params = extern struct {
    m: u32,
    padded_m: u32,
    k: u32,
    _pad: u32 = 0,
};

pub const MoeParams = extern struct {
    m: u32,
    hidden: u32,
    inter: u32,
    top_k: u32,
    gate_cap: f32,
    up_cap: f32,
};

pub const MoeGroupParams = extern struct {
    m: u32,
    num_experts: u32,
    top_k: u32,
    w13_n_tiles: u32,
    w2_n_tiles: u32,
};

pub const MoeChunkMeta = extern struct {
    expert_id: u32,
    start: u32,
    count: u32,
    _pad: u32 = 0,
};

pub const EmbedParams = extern struct {
    m: u32,
    hidden: u32,
    use_preloaded: u32 = 0,
    image_token_id: u32 = 200_054,
    eps: f32 = 1e-6,
};

pub const RmsNormParams = extern struct {
    m: u32,
    dim: u32,
    has_weight: u32 = 1,
    eps: f32 = 1e-6,
};

pub const BlockAttnResParams = extern struct {
    m: u32,
    dim: u32,
    block_stride_elems: u32,
    num_blocks: u32,
    has_partial: u32,
    num_queries: u32,
    eps: f32 = 1e-6,
};

pub const BlockAttnResMultiParams = extern struct {
    m: u32,
    dim: u32,
    block_stride_elems: u32,
    num_blocks: u32,
    has_partial: u32,
    num_queries: u32,
    fuse_rms_norm: u32 = 0,
    norm_w_stride_elems: u32 = 0,
    eps: f32 = 1e-6,
};

pub const MessageGateParams = extern struct {
    m: u32,
    dim: u32,
    rank: u32,
    eps: f32 = 1e-6,
};

pub const ShortConvParams = extern struct {
    m: u32,
    channels: u32,
    num_heads: u32 = 1,
    head_dim: u32 = 1,
    save_per_token: u32 = 0,
};

pub const ShortConvFusedParams = extern struct {
    m: u32,
    channels: u32,
    num_heads: u32 = 1,
    head_dim: u32 = 1,
    save_per_token: u32 = 0,
    add_residual: u32 = 0,
    restore_snap_idx: i32 = -1,
    _pad: u32 = 0,
};

pub const SconvCkptParams = extern struct {
    slot_stride_elems: u64,
    channels: u32,
    num_ckpts: u32,
    ckpt_tok_counts: [32]u32 = @splat(0),
    ckpt_slots: [32]u32 = @splat(0),
};

pub const PrepQrParams = extern struct {
    m: u32,
    num_heads: u32,
    head_dim: u32,
    d_rel: u32,
    start_pos: u32,
    is_global: u32,
    n_floor: u32,
    log_alpha: f32,
    qk_thresh: f32,
    rel_thresh: f32,
};

pub const PrepKvParams = extern struct {
    m: u32,
    num_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    cache_cap: u32,
    qk_thresh: f32,
    eps: f32 = 1e-6,
};

pub const PrepKvHmParams = extern struct {
    m: u32,
    num_kv_heads: u32,
    head_dim: u32,
    cache_cap: u32,
    cache_mask: u32,
    qk_thresh: f32,
    eps: f32 = 1e-6,
};

pub const KvShortConvPrepParams = extern struct {
    m: u32,
    num_kv_heads: u32,
    head_dim: u32,
    is_dynamic: u32,
    save_per_token: u32 = 0,
    restore_snap_idx: i32 = -1,
    cache_cap: u32,
    cache_mask: u32,
    qk_thresh: f32,
    eps: f32 = 1e-6,
};

pub const Inkling2SdpaParams = extern struct {
    m: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    start_pos: u32,
    window_size: u32,
    is_global: u32,
    cache_cap: u32,
};

pub const Inkling2SdpaHmParams = extern struct {
    m: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    window_size: u32,
    is_global: u32,
    cache_cap: u32,
    cache_mask: u32,
    num_splits: u32 = 1,
    rel_transposed: u32 = 1,
};

pub const RouterParams = extern struct {
    m: u32,
    num_experts: u32,
    top_k: u32,
    route_scale: f32,
};

pub const RouterFusedParams = extern struct {
    m: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    route_scale: f32,
    _pad: u32 = 0,
};

pub const KvShortConvBatchedParams = extern struct {
    kv_slot_stride_elems: u64,
    sconv_slot_stride_elems: u64,
    m: u32,
    num_kv_heads: u32,
    head_dim: u32,
    is_dynamic: u32,
    cache_cap: u32,
    cache_mask: u32,
    qk_thresh: f32,
    eps: f32 = 1e-6,
};

pub const ShortConvBatchedParams = extern struct {
    sconv_slot_stride_elems: u64,
    m: u32,
    channels: u32,
    add_residual: u32,
    _pad: u32 = 0,
};

pub const Inkling2SdpaBatchedParams = extern struct {
    kv_slot_stride_elems: u64,
    m: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    window_size: u32,
    is_global: u32,
    cache_cap: u32,
    cache_mask: u32,
    num_splits: u32 = 1,
    rel_transposed: u32 = 1,
};

pub const BatchSpecSlotMeta = extern struct {
    slot_id: u32,
    tok_offset: u32,
    tok_count: u32,
    restore_snap_idx: i32,
};

pub const ShortConvBatchedSpecParams = extern struct {
    num_slots: u32,
    channels: u32,
    add_residual: u32,
    save_per_token: u32,
    sconv_slot_stride_elems: u64,
    sconv_snap_slot_stride_elems: u64,
};

pub const KvShortConvBatchedSpecParams = extern struct {
    num_slots: u32,
    num_kv_heads: u32,
    head_dim: u32,
    is_dynamic: u32,
    save_per_token: u32,
    cache_cap: u32,
    cache_mask: u32,
    qk_thresh: f32,
    eps: f32 = 1e-6,
    _pad: u32 = 0,
    sconv_slot_stride_elems: u64,
    sconv_snap_slot_stride_elems: u64,
    kv_slot_stride_elems: u64,
};

pub const Inkling2SdpaBatchedSpecParams = extern struct {
    num_slots: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    window_size: u32,
    is_global: u32,
    cache_cap: u32,
    cache_mask: u32,
    num_splits: u32 = 1,
    rel_transposed: u32 = 1,
    kv_slot_stride_elems: u64,
};

pub const ArgmaxRowsParams = extern struct {
    m: u32,
    vocab_size: u32,
    out_offset: u32 = 0,
    mask: OutputTokenMask = .{},
};

pub const TopkSumexpParams = extern struct {
    m: u32,
    vocab_size: u32,
    top_k: u32,
    inv_temp: f32,
    mask: OutputTokenMask = .{},
    suppressed_logit: f32 = OutputTokenMask.suppressed_logit,
};

pub const ElemParams = extern struct {
    count: u32,
};

pub const VisionLnParams = extern struct {
    n_tokens: u32,
    dim: u32,
    eps: f32 = 1e-5,
};

pub const VisionRopeParams = extern struct {
    n_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    grid_w: u32,
    theta: f32 = 10000.0,
};

pub const VisionSdpaParams = extern struct {
    n_tokens: u32,
    num_heads: u32,
    head_dim: u32,
};

pub const LayerScaleParams = extern struct {
    n_tokens: u32,
    dim: u32,
};

pub const VisionPatchParams = extern struct {
    grid_h: u32,
    grid_w: u32,
    patch_size: u32,
    _pad: u32 = 0,
};

pub const VisionPosEmbParams = extern struct {
    grid_h: u32,
    grid_w: u32,
    src_grid: u32,
    hidden: u32,
};

pub const VisionMergeParams = extern struct {
    grid_h: u32,
    grid_w: u32,
    merge: u32,
    hidden: u32,
};

pub const DSparkMixParams = extern struct {
    m: u32,
    dim: u32,
    tap_count: u32,
    tap_stride_elems: u32,
    eps: f32 = 1e-6,
};

pub const DSparkRopeParams = extern struct {
    m: u32,
    num_heads: u32,
    head_dim: u32,
    start_pos: u32,
    cache_cap: u32,
    write_to_cache: u32,
    rope_theta: f32,
    eps: f32 = 1e-6,
};

pub const DSparkSdpaParams = extern struct {
    block_size: u32,
    ctx_len: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    window_size: u32,
    is_sliding: u32,
    cache_cap: u32,
};

pub const DSparkGateUpParams = extern struct {
    m: u32,
    inter: u32,
    k: u32,
    _pad: u32 = 0,
};

pub const DSparkMarkovParams = extern struct {
    rank: u32,
    hidden: u32,
    prev_tok: u32,
};

pub const DSparkMarkovDevParams = extern struct {
    rank: u32,
    hidden: u32,
    tok_index: u32,
    reset_state: u32,
};

pub const DSparkBlockInitParams = extern struct {
    block_size: u32,
    hidden: u32,
    anchor_tok: u32,
};

pub const Inkling2KernelLib = struct {
    lib: Library,

    // Dense BF16 linear / GEMM / fused-4 / unembed argmax
    bf16_linear_f32: Pipeline,
    bf16_gemv_multi_f32: Pipeline,
    bf16_gemm_f32: Pipeline,
    bf16_linear_fused4_f32: Pipeline,
    bf16_unembed_argmax_stage1: Pipeline,
    bf16_unembed_argmax_stage2: Pipeline,

    // MoE decode & indirect grouped GEMM
    nvfp4_moe_gate_up_swiglu: Pipeline,
    nvfp4_moe_down_combine: Pipeline,
    mxfp8_moe_gate_up_swiglu: Pipeline,
    mxfp8_moe_down_combine: Pipeline,
    moe_group_tokens: Pipeline,
    nvfp4_moe_grouped_gate_up_swiglu: Pipeline,
    nvfp4_moe_grouped_down: Pipeline,
    mxfp8_moe_grouped_gate_up_swiglu: Pipeline,
    mxfp8_moe_grouped_down: Pipeline,
    moe_weighted_reduce: Pipeline,
    bf16_moe_gate_up_swiglu: Pipeline,
    bf16_moe_down_combine: Pipeline,

    // Core structural & attention kernels
    embed_lookup_rms_norm: Pipeline,
    embed_lookup_rms_norm_a8g64: Pipeline,
    rms_norm_f32: Pipeline,
    block_attn_residual: Pipeline,
    block_attn_residual_multi: Pipeline,
    message_gate_prepare_pair: Pipeline,
    message_gate_combine: Pipeline,
    short_conv_seq: Pipeline,
    dynamic_short_conv_seq: Pipeline,
    short_conv_seq_fused: Pipeline,
    dynamic_short_conv_seq_fused: Pipeline,
    prepare_qr_heads: Pipeline,
    prepare_qr_heads_posbuf: Pipeline,
    prepare_kv_and_append_cache: Pipeline,
    prepare_kv_and_append_cache_hm: Pipeline,
    kv_short_conv_prep_append: Pipeline,
    inkling2_sdpa: Pipeline,
    inkling2_sdpa_decode_gqa_splitk: Pipeline,
    inkling2_sdpa_splitk_combine: Pipeline,
    inkling2_sdpa_prefill_flash: Pipeline,
    moe_router_topk: Pipeline,
    argmax_rows_f32: Pipeline,
    topk_sumexp_rows_f32: Pipeline,
    vec_add_f32: Pipeline,
    copy_f32: Pipeline,

    // Vision tower
    vision_layernorm_f32: Pipeline,
    vision_rope_2d: Pipeline,
    vision_sdpa: Pipeline,
    vision_gelu_f32: Pipeline,
    vision_layerscale_add: Pipeline,
    vision_sdpa_flash: ?Pipeline = null,
    vision_rgba_to_patches_f32: ?Pipeline = null,
    vision_add_cls_pos: ?Pipeline = null,
    vision_spatial_merge: ?Pipeline = null,

    // Wave 3 decode fusions, Q4_0 draft unembed, & slotted continuous-batching decode (optional until kernel merge)
    moe_router_linear_topk: ?Pipeline = null,
    message_gate_combine_rmsnorm: ?Pipeline = null,
    quantize_bf16_to_q4_0: ?Pipeline = null,
    q4_0_unembed_argmax_stage1: ?Pipeline = null,
    prepare_qr_heads_batched: ?Pipeline = null,
    kv_short_conv_prep_append_batched: ?Pipeline = null,
    short_conv_seq_fused_batched: ?Pipeline = null,
    inkling2_sdpa_decode_gqa_splitk_batched: ?Pipeline = null,

    // Wave 4 parallel prefill short-conv & 64x64 NAX BF16 GEMM (optional until kernel merge)
    kv_short_conv_prep_append_prefill: ?Pipeline = null,
    short_conv_seq_prefill: ?Pipeline = null,
    bf16_gemm_64x64_f32: ?Pipeline = null,

    // Wave 5 multi-token NAX fused-4 GEMM, message-gate NAX, 128x128 GEMM, Vision GELU/Flash64, & DirX 64x128 MoE prefill
    bf16_gemm_fused4_f32: ?Pipeline = null,
    message_gate_combine_nax: ?Pipeline = null,
    bf16_gemm_128x128_f32: ?Pipeline = null,
    bf16_gemm_gelu_f32: ?Pipeline = null,
    vision_sdpa_flash_64: ?Pipeline = null,
    moe_group_tokens_prefill: ?Pipeline = null,
    moe_gather_x_half: ?Pipeline = null,
    moe_gather_x_bf16: ?Pipeline = null,
    nvfp4_moe_grouped_w13_dirx: ?Pipeline = null,
    nvfp4_moe_grouped_w2_dirx: ?Pipeline = null,
    mxfp8_moe_grouped_w13_dirx: ?Pipeline = null,
    mxfp8_moe_grouped_w2_dirx: ?Pipeline = null,

    // Wave 6 split-bucket grouped MoE, high-occupancy m=2..16 linears, multi-query verify SDPA,
    // high-occupancy kv_sconv, 96x128 db DirX MoE, BR=64 FlashAttention, fused msg_prep+down,
    // BF16-input 128x128 GEMM / unembed, and Q8_0/Q4_0 DSpark 3-layer block kernels
    moe_group_tokens_split: ?Pipeline = null,
    nvfp4_moe_grouped_w13_lo: ?Pipeline = null,
    nvfp4_moe_grouped_w2_lo: ?Pipeline = null,
    mxfp8_moe_grouped_w13_lo: ?Pipeline = null,
    mxfp8_moe_grouped_w2_lo: ?Pipeline = null,
    bf16_gemv_multi_smalln_f32: ?Pipeline = null,
    bf16_gemv_fused4_multi_f32: ?Pipeline = null,
    bf16_gemm_8x32_f32: ?Pipeline = null,
    bf16_gemm_fused4_8x32_f32: ?Pipeline = null,
    f32_to_bf16_pad: ?Pipeline = null,
    bf16_unembed_argmax_stage1_bf16: ?Pipeline = null,
    bf16_gemm_128x128_bf16_in: ?Pipeline = null,
    inkling2_sdpa_verify_gqa_splitk: ?Pipeline = null,
    kv_short_conv_prep_append_verify: ?Pipeline = null,
    moe_group_tokens_prefill_96: ?Pipeline = null,
    nvfp4_moe_grouped_w13_dirx_96: ?Pipeline = null,
    nvfp4_moe_grouped_w2_dirx_96: ?Pipeline = null,
    mxfp8_moe_grouped_w13_dirx_96: ?Pipeline = null,
    mxfp8_moe_grouped_w2_dirx_96: ?Pipeline = null,
    inkling2_sdpa_prefill_flash_64: ?Pipeline = null,
    message_gate_prep_down_f32: ?Pipeline = null,
    message_gate_prep_down_smallm_f32: ?Pipeline = null,
    quantize_bf16_to_q8_0: ?Pipeline = null,
    q8_0_gemm_8x32_f32: ?Pipeline = null,
    q4_0_gemm_8x32_f32: ?Pipeline = null,
    q8_0_gemm_fused3_8x32_f32: ?Pipeline = null,

    // Wave 7 single-dispatch m=2..16 MoE (*_v8), BF16 moe_down_out prefill, fused 128x128 BF16-in GEMM,
    // and multi-token-per-slot batched speculative verify (B=2..4, m_total <= 16)
    moe_group_tokens_v8: ?Pipeline = null,
    nvfp4_moe_grouped_w13_v8: ?Pipeline = null,
    nvfp4_moe_grouped_w2_v8: ?Pipeline = null,
    mxfp8_moe_grouped_w13_v8: ?Pipeline = null,
    mxfp8_moe_grouped_w2_v8: ?Pipeline = null,
    nvfp4_moe_grouped_w2_dirx_bf16out: ?Pipeline = null,
    mxfp8_moe_grouped_w2_dirx_bf16out: ?Pipeline = null,
    moe_weighted_reduce_bf16: ?Pipeline = null,
    bf16_gemm_fused4_128x128_bf16_in: ?Pipeline = null,
    short_conv_seq_fused_batched_spec: ?Pipeline = null,
    kv_short_conv_prep_append_batched_spec: ?Pipeline = null,
    inkling2_sdpa_verify_gqa_splitk_batched: ?Pipeline = null,

    // Wave 8 native BF16 activation pipeline (eliminates f32_to_bf16_pad & halves activation DRAM!)
    block_attn_residual_multi_bf16out: ?Pipeline = null,
    rms_norm_f32_to_bf16: ?Pipeline = null,
    moe_gather_bf16_to_half: ?Pipeline = null,
    moe_gather_bf16_to_bf16: ?Pipeline = null,
    bf16_gemv_multi_bf16in: ?Pipeline = null,
    bf16_gemv_fused4_multi_bf16in: ?Pipeline = null,
    nvfp4_moe_grouped_w13_v8_bf16in: ?Pipeline = null,
    mxfp8_moe_grouped_w13_v8_bf16in: ?Pipeline = null,
    bf16_gemm_64x64_bf16_in: ?Pipeline = null,
    bf16_gemm_bf16_in: ?Pipeline = null,
    bf16_gemm_fused4_bf16_in: ?Pipeline = null,
    inkling2_sdpa_prefill_flash_bf16out: ?Pipeline = null,

    // Wave 9 end-to-end BF16 activation graph (m >= 2), GQA shared-KV prefill FlashAttention,
    // BF16/atomic w2_v8, and multi-M-tile DirX MoE (optional until kernel merge)
    embed_lookup_rms_norm_bf16out: ?Pipeline = null,
    embed_lookup_rms_norm_bf16out_a8g64: ?Pipeline = null,
    rms_norm_bf16_io: ?Pipeline = null,
    copy_bf16: ?Pipeline = null,
    copy_bf16_to_f32: ?Pipeline = null,
    block_attn_residual_multi_bf16_io: ?Pipeline = null,
    block_attn_residual_multi_bf16in: ?Pipeline = null,
    bf16_gemv_multi_bf16_io: ?Pipeline = null,
    bf16_gemv_fused4_multi_bf16_io: ?Pipeline = null,
    bf16_gemm_bf16_io: ?Pipeline = null,
    bf16_gemm_64x64_bf16_io: ?Pipeline = null,
    bf16_gemm_128x128_bf16_io: ?Pipeline = null,
    bf16_gemm_fused4_bf16_io: ?Pipeline = null,
    bf16_gemm_fused4_128x128_bf16_io: ?Pipeline = null,
    message_gate_prep_down_bf16in: ?Pipeline = null,
    message_gate_prep_down_smallm_bf16in: ?Pipeline = null,
    message_gate_combine_nax_bf16_io: ?Pipeline = null,
    prepare_qr_heads_posbuf_bf16_io: ?Pipeline = null,
    prepare_qr_heads_batched_bf16_io: ?Pipeline = null,
    kv_short_conv_prep_append_bf16in: ?Pipeline = null,
    kv_short_conv_prep_append_prefill_bf16in: ?Pipeline = null,
    kv_short_conv_prep_append_verify_bf16in: ?Pipeline = null,
    kv_short_conv_prep_append_batched_bf16in: ?Pipeline = null,
    kv_short_conv_prep_append_batched_spec_bf16in: ?Pipeline = null,
    short_conv_seq_prefill_bf16_io: ?Pipeline = null,
    short_conv_seq_fused_bf16_io: ?Pipeline = null,
    short_conv_seq_fused_batched_bf16_io: ?Pipeline = null,
    moe_reduce8_short_conv_batched_bf16_io: ?Pipeline = null,
    short_conv_seq_fused_batched_spec_bf16_io: ?Pipeline = null,
    inkling2_sdpa_prefill_flash_bf16_io: ?Pipeline = null,
    inkling2_sdpa_prefill_flash_gqa_bf16out: ?Pipeline = null,
    inkling2_sdpa_prefill_flash_gqa_bf16_io: ?Pipeline = null,
    inkling2_sdpa_verify_gqa_splitk_bf16_io: ?Pipeline = null,
    inkling2_sdpa_verify_gqa_splitk_batched_bf16_io: ?Pipeline = null,
    inkling2_sdpa_decode_gqa_splitk_bf16_io: ?Pipeline = null,
    inkling2_sdpa_decode_gqa_splitk_batched_bf16_io: ?Pipeline = null,
    inkling2_sdpa_splitk_combine_bf16_io: ?Pipeline = null,
    moe_weighted_reduce_bf16_io: ?Pipeline = null,
    nvfp4_moe_grouped_w2_v8_bf16out: ?Pipeline = null,
    mxfp8_moe_grouped_w2_v8_bf16out: ?Pipeline = null,

    // Wave 10 in-pass ShortConv checkpoints, rollback_buf verify, m=1..16 router small-N GEMV,
    // and 3-stage multi-TG parallel MoE prefill grouping
    sconv_save_ckpts_bf16in: ?Pipeline = null,
    sconv_save_ckpts_f32in: ?Pipeline = null,
    short_conv_seq_fused_bf16_io_rb: ?Pipeline = null,
    kv_short_conv_prep_append_bf16in_rb: ?Pipeline = null,
    kv_short_conv_prep_append_verify_bf16in_rb: ?Pipeline = null,
    bf16_gemv_smalln_m16_bf16in: ?Pipeline = null,
    moe_group_prefill_hist: ?Pipeline = null,
    moe_group_prefill_scan: ?Pipeline = null,
    moe_group_prefill_scatter: ?Pipeline = null,

    // Wave 11 split concurrent v8 grouped MoE (lo cnt=1..3 + hi cnt=4..16) and m=1 end-to-end BF16 MoE
    moe_group_tokens_v8_split: ?Pipeline = null,
    nvfp4_moe_grouped_w13_v8_lo_bf16in: ?Pipeline = null,
    nvfp4_moe_grouped_w13_v8_hi_bf16in: ?Pipeline = null,
    nvfp4_moe_grouped_w2_v8_lo_bf16out: ?Pipeline = null,
    nvfp4_moe_grouped_w2_v8_hi_bf16out: ?Pipeline = null,
    mxfp8_moe_grouped_w13_v8_lo_bf16in: ?Pipeline = null,
    mxfp8_moe_grouped_w13_v8_hi_bf16in: ?Pipeline = null,
    mxfp8_moe_grouped_w2_v8_lo_bf16out: ?Pipeline = null,
    mxfp8_moe_grouped_w2_v8_hi_bf16out: ?Pipeline = null,
    nvfp4_moe_gate_up_swiglu_bf16in: ?Pipeline = null,
    nvfp4_moe_down_combine_bf16out: ?Pipeline = null,
    mxfp8_moe_gate_up_swiglu_bf16in: ?Pipeline = null,
    mxfp8_moe_down_combine_bf16out: ?Pipeline = null,

    // Native DSpark drafter
    dspark_mix_taps: Pipeline,
    dspark_head_norm_rope: Pipeline,
    dspark_sdpa: Pipeline,
    dspark_swiglu: Pipeline,
    dspark_gate_up_swiglu: Pipeline,
    dspark_markov_pack: Pipeline,
    dspark_markov_pack_dev: Pipeline,
    dspark_markov_update: Pipeline,
    dspark_init_block: Pipeline,
    dspark_init_block_a8g64: Pipeline,

    // Dedicated modular HINT8-PC / HINT8-B256 kernel library (`kernels/hint8.metal`)
    hint8: ?hint8_mod.Hint8KernelLib = null,

    pub fn init(device: *Device) MetalError!Inkling2KernelLib {
        var lib = try device.loadLibraryFromData(INKLING2_METALLIB_BYTES);
        errdefer lib.deinit();

        var self: Inkling2KernelLib = undefined;
        self.lib = lib;

        const opt_tg128_simd = metal.pipeline.PipelineOptions{
            .max_total_threads_per_threadgroup = 128,
            .tg_size_multiple_of_simd = true,
        };
        const opt_tg256_simd = metal.pipeline.PipelineOptions{
            .max_total_threads_per_threadgroup = 256,
            .tg_size_multiple_of_simd = true,
        };
        const opt_tg32_simd = metal.pipeline.PipelineOptions{
            .max_total_threads_per_threadgroup = 32,
            .tg_size_multiple_of_simd = true,
        };
        const opt_tg256 = metal.pipeline.PipelineOptions{
            .max_total_threads_per_threadgroup = 256,
        };

        const jobs = [_]Pipeline.ParallelJob{
            .{ .fn_name = "bf16_linear_f32", .dst_req = &self.bf16_linear_f32, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemv_multi_f32", .dst_req = &self.bf16_gemv_multi_f32, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_f32", .dst_req = &self.bf16_gemm_f32, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_linear_fused4_f32", .dst_req = &self.bf16_linear_fused4_f32, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_unembed_argmax_stage1", .dst_req = &self.bf16_unembed_argmax_stage1, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_unembed_argmax_stage2", .dst_req = &self.bf16_unembed_argmax_stage2, .options = opt_tg256_simd },
            .{ .fn_name = "nvfp4_moe_gate_up_swiglu", .dst_req = &self.nvfp4_moe_gate_up_swiglu, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_down_combine", .dst_req = &self.nvfp4_moe_down_combine, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_gate_up_swiglu", .dst_req = &self.mxfp8_moe_gate_up_swiglu, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_down_combine", .dst_req = &self.mxfp8_moe_down_combine, .options = opt_tg128_simd },
            .{ .fn_name = "moe_group_tokens", .dst_req = &self.moe_group_tokens, .options = opt_tg256_simd },
            .{ .fn_name = "nvfp4_moe_grouped_gate_up_swiglu", .dst_req = &self.nvfp4_moe_grouped_gate_up_swiglu, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_down", .dst_req = &self.nvfp4_moe_grouped_down, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_gate_up_swiglu", .dst_req = &self.mxfp8_moe_grouped_gate_up_swiglu, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_down", .dst_req = &self.mxfp8_moe_grouped_down, .options = opt_tg128_simd },
            .{ .fn_name = "moe_weighted_reduce", .dst_req = &self.moe_weighted_reduce, .options = opt_tg256 },
            .{ .fn_name = "bf16_moe_gate_up_swiglu", .dst_req = &self.bf16_moe_gate_up_swiglu, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_moe_down_combine", .dst_req = &self.bf16_moe_down_combine, .options = opt_tg128_simd },
            .{ .fn_name = "embed_lookup_rms_norm", .dst_req = &self.embed_lookup_rms_norm, .options = opt_tg256_simd },
            .{ .fn_name = "embed_lookup_rms_norm_a8g64", .dst_req = &self.embed_lookup_rms_norm_a8g64, .options = opt_tg256_simd },
            .{ .fn_name = "rms_norm_f32", .dst_req = &self.rms_norm_f32, .options = opt_tg256_simd },
            .{ .fn_name = "block_attn_residual", .dst_req = &self.block_attn_residual, .options = opt_tg256_simd },
            .{ .fn_name = "block_attn_residual_multi", .dst_req = &self.block_attn_residual_multi, .options = opt_tg256_simd },
            .{ .fn_name = "message_gate_prepare_pair", .dst_req = &self.message_gate_prepare_pair, .options = opt_tg256_simd },
            .{ .fn_name = "message_gate_combine", .dst_req = &self.message_gate_combine, .options = opt_tg256 },
            .{ .fn_name = "short_conv_seq", .dst_req = &self.short_conv_seq, .options = opt_tg256 },
            .{ .fn_name = "dynamic_short_conv_seq", .dst_req = &self.dynamic_short_conv_seq, .options = opt_tg256 },
            .{ .fn_name = "short_conv_seq_fused", .dst_req = &self.short_conv_seq_fused, .options = opt_tg256 },
            .{ .fn_name = "dynamic_short_conv_seq_fused", .dst_req = &self.dynamic_short_conv_seq_fused, .options = opt_tg256 },
            .{ .fn_name = "prepare_qr_heads", .dst_req = &self.prepare_qr_heads, .options = opt_tg128_simd },
            .{ .fn_name = "prepare_qr_heads_posbuf", .dst_req = &self.prepare_qr_heads_posbuf, .options = opt_tg128_simd },
            .{ .fn_name = "prepare_kv_and_append_cache", .dst_req = &self.prepare_kv_and_append_cache, .options = opt_tg128_simd },
            .{ .fn_name = "prepare_kv_and_append_cache_hm", .dst_req = &self.prepare_kv_and_append_cache_hm, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append", .dst_req = &self.kv_short_conv_prep_append, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa", .dst_req = &self.inkling2_sdpa, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_decode_gqa_splitk", .dst_req = &self.inkling2_sdpa_decode_gqa_splitk, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_splitk_combine", .dst_req = &self.inkling2_sdpa_splitk_combine, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_prefill_flash", .dst_req = &self.inkling2_sdpa_prefill_flash, .options = opt_tg128_simd },
            .{ .fn_name = "moe_router_topk", .dst_req = &self.moe_router_topk, .options = opt_tg32_simd },
            .{ .fn_name = "argmax_rows_f32", .dst_req = &self.argmax_rows_f32, .options = opt_tg256_simd },
            .{ .fn_name = "topk_sumexp_rows_f32", .dst_req = &self.topk_sumexp_rows_f32, .options = opt_tg256_simd },
            .{ .fn_name = "vec_add_f32", .dst_req = &self.vec_add_f32, .options = opt_tg256 },
            .{ .fn_name = "copy_f32", .dst_req = &self.copy_f32, .options = opt_tg256 },
            .{ .fn_name = "vision_layernorm_f32", .dst_req = &self.vision_layernorm_f32, .options = opt_tg256_simd },
            .{ .fn_name = "vision_rope_2d", .dst_req = &self.vision_rope_2d },
            .{ .fn_name = "vision_sdpa", .dst_req = &self.vision_sdpa, .options = opt_tg128_simd },
            .{ .fn_name = "vision_gelu_f32", .dst_req = &self.vision_gelu_f32, .options = opt_tg256 },
            .{ .fn_name = "vision_layerscale_add", .dst_req = &self.vision_layerscale_add, .options = opt_tg256 },
            .{ .fn_name = "vision_sdpa_flash", .dst_opt = &self.vision_sdpa_flash, .options = opt_tg128_simd },
            .{ .fn_name = "vision_rgba_to_patches_f32", .dst_opt = &self.vision_rgba_to_patches_f32, .options = opt_tg128_simd },
            .{ .fn_name = "vision_add_cls_pos", .dst_opt = &self.vision_add_cls_pos, .options = opt_tg256_simd },
            .{ .fn_name = "vision_spatial_merge", .dst_opt = &self.vision_spatial_merge, .options = opt_tg256_simd },
            .{ .fn_name = "moe_router_linear_topk", .dst_opt = &self.moe_router_linear_topk, .options = opt_tg256_simd },
            .{ .fn_name = "message_gate_combine_rmsnorm", .dst_opt = &self.message_gate_combine_rmsnorm, .options = opt_tg256_simd },
            .{ .fn_name = "quantize_bf16_to_q4_0", .dst_opt = &self.quantize_bf16_to_q4_0, .options = opt_tg128_simd },
            .{ .fn_name = "q4_0_unembed_argmax_stage1", .dst_opt = &self.q4_0_unembed_argmax_stage1, .options = opt_tg128_simd },
            .{ .fn_name = "prepare_qr_heads_batched", .dst_opt = &self.prepare_qr_heads_batched, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_batched", .dst_opt = &self.kv_short_conv_prep_append_batched, .options = opt_tg128_simd },
            .{ .fn_name = "short_conv_seq_fused_batched", .dst_opt = &self.short_conv_seq_fused_batched, .options = opt_tg256 },
            .{ .fn_name = "inkling2_sdpa_decode_gqa_splitk_batched", .dst_opt = &self.inkling2_sdpa_decode_gqa_splitk_batched, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_prefill", .dst_opt = &self.kv_short_conv_prep_append_prefill, .options = opt_tg128_simd },
            .{ .fn_name = "short_conv_seq_prefill", .dst_opt = &self.short_conv_seq_prefill, .options = opt_tg256 },
            .{ .fn_name = "bf16_gemm_64x64_f32", .dst_opt = &self.bf16_gemm_64x64_f32, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_fused4_f32", .dst_opt = &self.bf16_gemm_fused4_f32, .options = opt_tg128_simd },
            .{ .fn_name = "message_gate_combine_nax", .dst_opt = &self.message_gate_combine_nax, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_128x128_f32", .dst_opt = &self.bf16_gemm_128x128_f32, .options = opt_tg256_simd },
            .{ .fn_name = "bf16_gemm_gelu_f32", .dst_opt = &self.bf16_gemm_gelu_f32, .options = opt_tg128_simd },
            .{ .fn_name = "vision_sdpa_flash_64", .dst_opt = &self.vision_sdpa_flash_64, .options = opt_tg256_simd },
            .{ .fn_name = "moe_group_tokens_prefill", .dst_opt = &self.moe_group_tokens_prefill, .options = opt_tg256_simd },
            .{ .fn_name = "moe_gather_x_half", .dst_opt = &self.moe_gather_x_half, .options = opt_tg256_simd },
            .{ .fn_name = "moe_gather_x_bf16", .dst_opt = &self.moe_gather_x_bf16, .options = opt_tg256_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w13_dirx", .dst_opt = &self.nvfp4_moe_grouped_w13_dirx, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w2_dirx", .dst_opt = &self.nvfp4_moe_grouped_w2_dirx, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w13_dirx", .dst_opt = &self.mxfp8_moe_grouped_w13_dirx, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w2_dirx", .dst_opt = &self.mxfp8_moe_grouped_w2_dirx, .options = opt_tg128_simd },
            .{ .fn_name = "moe_group_tokens_split", .dst_opt = &self.moe_group_tokens_split, .options = opt_tg256_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w13_lo", .dst_opt = &self.nvfp4_moe_grouped_w13_lo, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w2_lo", .dst_opt = &self.nvfp4_moe_grouped_w2_lo, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w13_lo", .dst_opt = &self.mxfp8_moe_grouped_w13_lo, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w2_lo", .dst_opt = &self.mxfp8_moe_grouped_w2_lo, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemv_multi_smalln_f32", .dst_opt = &self.bf16_gemv_multi_smalln_f32, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemv_fused4_multi_f32", .dst_opt = &self.bf16_gemv_fused4_multi_f32, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_8x32_f32", .dst_opt = &self.bf16_gemm_8x32_f32, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_fused4_8x32_f32", .dst_opt = &self.bf16_gemm_fused4_8x32_f32, .options = opt_tg128_simd },
            .{ .fn_name = "f32_to_bf16_pad", .dst_opt = &self.f32_to_bf16_pad, .options = opt_tg256 },
            .{ .fn_name = "bf16_unembed_argmax_stage1_bf16", .dst_opt = &self.bf16_unembed_argmax_stage1_bf16, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_128x128_bf16_in", .dst_opt = &self.bf16_gemm_128x128_bf16_in, .options = opt_tg256_simd },
            .{ .fn_name = "inkling2_sdpa_verify_gqa_splitk", .dst_opt = &self.inkling2_sdpa_verify_gqa_splitk, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_verify", .dst_opt = &self.kv_short_conv_prep_append_verify, .options = opt_tg128_simd },
            .{ .fn_name = "moe_group_tokens_prefill_96", .dst_opt = &self.moe_group_tokens_prefill_96, .options = opt_tg256_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w13_dirx_96", .dst_opt = &self.nvfp4_moe_grouped_w13_dirx_96, .options = opt_tg256_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w2_dirx_96", .dst_opt = &self.nvfp4_moe_grouped_w2_dirx_96, .options = opt_tg256_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w13_dirx_96", .dst_opt = &self.mxfp8_moe_grouped_w13_dirx_96, .options = opt_tg256_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w2_dirx_96", .dst_opt = &self.mxfp8_moe_grouped_w2_dirx_96, .options = opt_tg256_simd },
            .{ .fn_name = "inkling2_sdpa_prefill_flash_64", .dst_opt = &self.inkling2_sdpa_prefill_flash_64, .options = opt_tg256_simd },
            .{ .fn_name = "message_gate_prep_down_f32", .dst_opt = &self.message_gate_prep_down_f32, .options = opt_tg128_simd },
            .{ .fn_name = "message_gate_prep_down_smallm_f32", .dst_opt = &self.message_gate_prep_down_smallm_f32, .options = opt_tg128_simd },
            .{ .fn_name = "quantize_bf16_to_q8_0", .dst_opt = &self.quantize_bf16_to_q8_0, .options = opt_tg128_simd },
            .{ .fn_name = "q8_0_gemm_8x32_f32", .dst_opt = &self.q8_0_gemm_8x32_f32, .options = opt_tg128_simd },
            .{ .fn_name = "q4_0_gemm_8x32_f32", .dst_opt = &self.q4_0_gemm_8x32_f32, .options = opt_tg128_simd },
            .{ .fn_name = "q8_0_gemm_fused3_8x32_f32", .dst_opt = &self.q8_0_gemm_fused3_8x32_f32, .options = opt_tg128_simd },
            .{ .fn_name = "moe_group_tokens_v8", .dst_opt = &self.moe_group_tokens_v8, .options = opt_tg256_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w13_v8", .dst_opt = &self.nvfp4_moe_grouped_w13_v8, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w2_v8", .dst_opt = &self.nvfp4_moe_grouped_w2_v8, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w13_v8", .dst_opt = &self.mxfp8_moe_grouped_w13_v8, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w2_v8", .dst_opt = &self.mxfp8_moe_grouped_w2_v8, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w2_dirx_bf16out", .dst_opt = &self.nvfp4_moe_grouped_w2_dirx_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w2_dirx_bf16out", .dst_opt = &self.mxfp8_moe_grouped_w2_dirx_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "moe_weighted_reduce_bf16", .dst_opt = &self.moe_weighted_reduce_bf16, .options = opt_tg256 },
            .{ .fn_name = "bf16_gemm_fused4_128x128_bf16_in", .dst_opt = &self.bf16_gemm_fused4_128x128_bf16_in, .options = opt_tg256_simd },
            .{ .fn_name = "short_conv_seq_fused_batched_spec", .dst_opt = &self.short_conv_seq_fused_batched_spec, .options = opt_tg256 },
            .{ .fn_name = "kv_short_conv_prep_append_batched_spec", .dst_opt = &self.kv_short_conv_prep_append_batched_spec, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_verify_gqa_splitk_batched", .dst_opt = &self.inkling2_sdpa_verify_gqa_splitk_batched, .options = opt_tg128_simd },
            .{ .fn_name = "block_attn_residual_multi_bf16out", .dst_opt = &self.block_attn_residual_multi_bf16out, .options = opt_tg256_simd },
            .{ .fn_name = "rms_norm_f32_to_bf16", .dst_opt = &self.rms_norm_f32_to_bf16, .options = opt_tg256_simd },
            .{ .fn_name = "moe_gather_bf16_to_half", .dst_opt = &self.moe_gather_bf16_to_half, .options = opt_tg256_simd },
            .{ .fn_name = "moe_gather_bf16_to_bf16", .dst_opt = &self.moe_gather_bf16_to_bf16, .options = opt_tg256_simd },
            .{ .fn_name = "bf16_gemv_multi_bf16in", .dst_opt = &self.bf16_gemv_multi_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemv_fused4_multi_bf16in", .dst_opt = &self.bf16_gemv_fused4_multi_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w13_v8_bf16in", .dst_opt = &self.nvfp4_moe_grouped_w13_v8_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w13_v8_bf16in", .dst_opt = &self.mxfp8_moe_grouped_w13_v8_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_64x64_bf16_in", .dst_opt = &self.bf16_gemm_64x64_bf16_in, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_bf16_in", .dst_opt = &self.bf16_gemm_bf16_in, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_fused4_bf16_in", .dst_opt = &self.bf16_gemm_fused4_bf16_in, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_prefill_flash_bf16out", .dst_opt = &self.inkling2_sdpa_prefill_flash_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "embed_lookup_rms_norm_bf16out", .dst_opt = &self.embed_lookup_rms_norm_bf16out, .options = opt_tg256_simd },
            .{ .fn_name = "embed_lookup_rms_norm_bf16out_a8g64", .dst_opt = &self.embed_lookup_rms_norm_bf16out_a8g64, .options = opt_tg256_simd },
            .{ .fn_name = "rms_norm_bf16_io", .dst_opt = &self.rms_norm_bf16_io, .options = opt_tg256_simd },
            .{ .fn_name = "copy_bf16", .dst_opt = &self.copy_bf16, .options = opt_tg256 },
            .{ .fn_name = "copy_bf16_to_f32", .dst_opt = &self.copy_bf16_to_f32, .options = opt_tg256 },
            .{ .fn_name = "block_attn_residual_multi_bf16_io", .dst_opt = &self.block_attn_residual_multi_bf16_io, .options = opt_tg256_simd },
            .{ .fn_name = "block_attn_residual_multi_bf16in", .dst_opt = &self.block_attn_residual_multi_bf16in, .options = opt_tg256_simd },
            .{ .fn_name = "bf16_gemv_multi_bf16_io", .dst_opt = &self.bf16_gemv_multi_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemv_fused4_multi_bf16_io", .dst_opt = &self.bf16_gemv_fused4_multi_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_bf16_io", .dst_opt = &self.bf16_gemm_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_64x64_bf16_io", .dst_opt = &self.bf16_gemm_64x64_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_128x128_bf16_io", .dst_opt = &self.bf16_gemm_128x128_bf16_io, .options = opt_tg256_simd },
            .{ .fn_name = "bf16_gemm_fused4_bf16_io", .dst_opt = &self.bf16_gemm_fused4_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemm_fused4_128x128_bf16_io", .dst_opt = &self.bf16_gemm_fused4_128x128_bf16_io, .options = opt_tg256_simd },
            .{ .fn_name = "message_gate_prep_down_bf16in", .dst_opt = &self.message_gate_prep_down_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "message_gate_prep_down_smallm_bf16in", .dst_opt = &self.message_gate_prep_down_smallm_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "message_gate_combine_nax_bf16_io", .dst_opt = &self.message_gate_combine_nax_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "prepare_qr_heads_posbuf_bf16_io", .dst_opt = &self.prepare_qr_heads_posbuf_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "prepare_qr_heads_batched_bf16_io", .dst_opt = &self.prepare_qr_heads_batched_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_bf16in", .dst_opt = &self.kv_short_conv_prep_append_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_prefill_bf16in", .dst_opt = &self.kv_short_conv_prep_append_prefill_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_verify_bf16in", .dst_opt = &self.kv_short_conv_prep_append_verify_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_batched_bf16in", .dst_opt = &self.kv_short_conv_prep_append_batched_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_batched_spec_bf16in", .dst_opt = &self.kv_short_conv_prep_append_batched_spec_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "short_conv_seq_prefill_bf16_io", .dst_opt = &self.short_conv_seq_prefill_bf16_io, .options = opt_tg256 },
            .{ .fn_name = "short_conv_seq_fused_bf16_io", .dst_opt = &self.short_conv_seq_fused_bf16_io, .options = opt_tg256 },
            .{ .fn_name = "short_conv_seq_fused_batched_bf16_io", .dst_opt = &self.short_conv_seq_fused_batched_bf16_io, .options = opt_tg256 },
            .{ .fn_name = "moe_reduce8_short_conv_batched_bf16_io", .dst_opt = &self.moe_reduce8_short_conv_batched_bf16_io, .options = opt_tg256 },
            .{ .fn_name = "short_conv_seq_fused_batched_spec_bf16_io", .dst_opt = &self.short_conv_seq_fused_batched_spec_bf16_io, .options = opt_tg256 },
            .{ .fn_name = "inkling2_sdpa_prefill_flash_bf16_io", .dst_opt = &self.inkling2_sdpa_prefill_flash_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_prefill_flash_gqa_bf16out", .dst_opt = &self.inkling2_sdpa_prefill_flash_gqa_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_prefill_flash_gqa_bf16_io", .dst_opt = &self.inkling2_sdpa_prefill_flash_gqa_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_verify_gqa_splitk_bf16_io", .dst_opt = &self.inkling2_sdpa_verify_gqa_splitk_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_verify_gqa_splitk_batched_bf16_io", .dst_opt = &self.inkling2_sdpa_verify_gqa_splitk_batched_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_decode_gqa_splitk_bf16_io", .dst_opt = &self.inkling2_sdpa_decode_gqa_splitk_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_decode_gqa_splitk_batched_bf16_io", .dst_opt = &self.inkling2_sdpa_decode_gqa_splitk_batched_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "inkling2_sdpa_splitk_combine_bf16_io", .dst_opt = &self.inkling2_sdpa_splitk_combine_bf16_io, .options = opt_tg128_simd },
            .{ .fn_name = "moe_weighted_reduce_bf16_io", .dst_opt = &self.moe_weighted_reduce_bf16_io, .options = opt_tg256 },
            .{ .fn_name = "nvfp4_moe_grouped_w2_v8_bf16out", .dst_opt = &self.nvfp4_moe_grouped_w2_v8_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w2_v8_bf16out", .dst_opt = &self.mxfp8_moe_grouped_w2_v8_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "sconv_save_ckpts_bf16in", .dst_opt = &self.sconv_save_ckpts_bf16in, .options = opt_tg256 },
            .{ .fn_name = "sconv_save_ckpts_f32in", .dst_opt = &self.sconv_save_ckpts_f32in, .options = opt_tg256 },
            .{ .fn_name = "short_conv_seq_fused_bf16_io_rb", .dst_opt = &self.short_conv_seq_fused_bf16_io_rb, .options = opt_tg256 },
            .{ .fn_name = "kv_short_conv_prep_append_bf16in_rb", .dst_opt = &self.kv_short_conv_prep_append_bf16in_rb, .options = opt_tg128_simd },
            .{ .fn_name = "kv_short_conv_prep_append_verify_bf16in_rb", .dst_opt = &self.kv_short_conv_prep_append_verify_bf16in_rb, .options = opt_tg128_simd },
            .{ .fn_name = "bf16_gemv_smalln_m16_bf16in", .dst_opt = &self.bf16_gemv_smalln_m16_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "moe_group_prefill_hist", .dst_opt = &self.moe_group_prefill_hist, .options = opt_tg256_simd },
            .{ .fn_name = "moe_group_prefill_scan", .dst_opt = &self.moe_group_prefill_scan, .options = opt_tg256_simd },
            .{ .fn_name = "moe_group_prefill_scatter", .dst_opt = &self.moe_group_prefill_scatter, .options = opt_tg256_simd },
            .{ .fn_name = "moe_group_tokens_v8_split", .dst_opt = &self.moe_group_tokens_v8_split, .options = opt_tg256_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w13_v8_lo_bf16in", .dst_opt = &self.nvfp4_moe_grouped_w13_v8_lo_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w13_v8_hi_bf16in", .dst_opt = &self.nvfp4_moe_grouped_w13_v8_hi_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w2_v8_lo_bf16out", .dst_opt = &self.nvfp4_moe_grouped_w2_v8_lo_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_grouped_w2_v8_hi_bf16out", .dst_opt = &self.nvfp4_moe_grouped_w2_v8_hi_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w13_v8_lo_bf16in", .dst_opt = &self.mxfp8_moe_grouped_w13_v8_lo_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w13_v8_hi_bf16in", .dst_opt = &self.mxfp8_moe_grouped_w13_v8_hi_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w2_v8_lo_bf16out", .dst_opt = &self.mxfp8_moe_grouped_w2_v8_lo_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_grouped_w2_v8_hi_bf16out", .dst_opt = &self.mxfp8_moe_grouped_w2_v8_hi_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_gate_up_swiglu_bf16in", .dst_opt = &self.nvfp4_moe_gate_up_swiglu_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "nvfp4_moe_down_combine_bf16out", .dst_opt = &self.nvfp4_moe_down_combine_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_gate_up_swiglu_bf16in", .dst_opt = &self.mxfp8_moe_gate_up_swiglu_bf16in, .options = opt_tg128_simd },
            .{ .fn_name = "mxfp8_moe_down_combine_bf16out", .dst_opt = &self.mxfp8_moe_down_combine_bf16out, .options = opt_tg128_simd },
            .{ .fn_name = "dspark_mix_taps", .dst_req = &self.dspark_mix_taps, .options = opt_tg256_simd },
            .{ .fn_name = "dspark_head_norm_rope", .dst_req = &self.dspark_head_norm_rope, .options = opt_tg128_simd },
            .{ .fn_name = "dspark_sdpa", .dst_req = &self.dspark_sdpa, .options = opt_tg128_simd },
            .{ .fn_name = "dspark_swiglu", .dst_req = &self.dspark_swiglu, .options = opt_tg256 },
            .{ .fn_name = "dspark_gate_up_swiglu", .dst_req = &self.dspark_gate_up_swiglu, .options = opt_tg128_simd },
            .{ .fn_name = "dspark_markov_pack", .dst_req = &self.dspark_markov_pack, .options = opt_tg256 },
            .{ .fn_name = "dspark_markov_pack_dev", .dst_req = &self.dspark_markov_pack_dev, .options = opt_tg256 },
            .{ .fn_name = "dspark_markov_update", .dst_req = &self.dspark_markov_update, .options = opt_tg256 },
            .{ .fn_name = "dspark_init_block", .dst_req = &self.dspark_init_block, .options = opt_tg256 },
            .{ .fn_name = "dspark_init_block_a8g64", .dst_req = &self.dspark_init_block_a8g64, .options = opt_tg256 },
        };
        try Pipeline.initManyParallel(device, &self.lib, &jobs);
        self.hint8 = try hint8_mod.Hint8KernelLib.init(device);
        return self;
    }

    pub fn deinit(self: *Inkling2KernelLib) void {
        self.bf16_linear_f32.deinit();
        self.bf16_gemv_multi_f32.deinit();
        self.bf16_gemm_f32.deinit();
        self.bf16_linear_fused4_f32.deinit();
        self.bf16_unembed_argmax_stage1.deinit();
        self.bf16_unembed_argmax_stage2.deinit();
        self.nvfp4_moe_gate_up_swiglu.deinit();
        self.nvfp4_moe_down_combine.deinit();
        self.mxfp8_moe_gate_up_swiglu.deinit();
        self.mxfp8_moe_down_combine.deinit();
        self.moe_group_tokens.deinit();
        self.nvfp4_moe_grouped_gate_up_swiglu.deinit();
        self.nvfp4_moe_grouped_down.deinit();
        self.mxfp8_moe_grouped_gate_up_swiglu.deinit();
        self.mxfp8_moe_grouped_down.deinit();
        self.moe_weighted_reduce.deinit();
        self.bf16_moe_gate_up_swiglu.deinit();
        self.bf16_moe_down_combine.deinit();
        self.embed_lookup_rms_norm.deinit();
        self.embed_lookup_rms_norm_a8g64.deinit();
        self.rms_norm_f32.deinit();
        self.block_attn_residual.deinit();
        self.block_attn_residual_multi.deinit();
        self.message_gate_prepare_pair.deinit();
        self.message_gate_combine.deinit();
        self.short_conv_seq.deinit();
        self.dynamic_short_conv_seq.deinit();
        self.short_conv_seq_fused.deinit();
        self.dynamic_short_conv_seq_fused.deinit();
        self.prepare_qr_heads.deinit();
        self.prepare_qr_heads_posbuf.deinit();
        self.prepare_kv_and_append_cache.deinit();
        self.prepare_kv_and_append_cache_hm.deinit();
        self.kv_short_conv_prep_append.deinit();
        self.inkling2_sdpa.deinit();
        self.inkling2_sdpa_decode_gqa_splitk.deinit();
        self.inkling2_sdpa_splitk_combine.deinit();
        self.inkling2_sdpa_prefill_flash.deinit();
        self.moe_router_topk.deinit();
        self.argmax_rows_f32.deinit();
        self.topk_sumexp_rows_f32.deinit();
        self.vec_add_f32.deinit();
        self.copy_f32.deinit();
        self.vision_layernorm_f32.deinit();
        self.vision_rope_2d.deinit();
        self.vision_sdpa.deinit();
        self.vision_gelu_f32.deinit();
        self.vision_layerscale_add.deinit();
        if (self.vision_sdpa_flash) |*p| p.deinit();
        if (self.vision_rgba_to_patches_f32) |*p| p.deinit();
        if (self.vision_add_cls_pos) |*p| p.deinit();
        if (self.vision_spatial_merge) |*p| p.deinit();
        if (self.moe_router_linear_topk) |*p| p.deinit();
        if (self.message_gate_combine_rmsnorm) |*p| p.deinit();
        if (self.quantize_bf16_to_q4_0) |*p| p.deinit();
        if (self.q4_0_unembed_argmax_stage1) |*p| p.deinit();
        if (self.prepare_qr_heads_batched) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_batched) |*p| p.deinit();
        if (self.short_conv_seq_fused_batched) |*p| p.deinit();
        if (self.inkling2_sdpa_decode_gqa_splitk_batched) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_prefill) |*p| p.deinit();
        if (self.short_conv_seq_prefill) |*p| p.deinit();
        if (self.bf16_gemm_64x64_f32) |*p| p.deinit();
        if (self.bf16_gemm_fused4_f32) |*p| p.deinit();
        if (self.message_gate_combine_nax) |*p| p.deinit();
        if (self.bf16_gemm_128x128_f32) |*p| p.deinit();
        if (self.bf16_gemm_gelu_f32) |*p| p.deinit();
        if (self.vision_sdpa_flash_64) |*p| p.deinit();
        if (self.moe_group_tokens_prefill) |*p| p.deinit();
        if (self.moe_gather_x_half) |*p| p.deinit();
        if (self.moe_gather_x_bf16) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w13_dirx) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w2_dirx) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w13_dirx) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w2_dirx) |*p| p.deinit();
        if (self.moe_group_tokens_split) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w13_lo) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w2_lo) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w13_lo) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w2_lo) |*p| p.deinit();
        if (self.bf16_gemv_multi_smalln_f32) |*p| p.deinit();
        if (self.bf16_gemv_fused4_multi_f32) |*p| p.deinit();
        if (self.bf16_gemm_8x32_f32) |*p| p.deinit();
        if (self.bf16_gemm_fused4_8x32_f32) |*p| p.deinit();
        if (self.f32_to_bf16_pad) |*p| p.deinit();
        if (self.bf16_unembed_argmax_stage1_bf16) |*p| p.deinit();
        if (self.bf16_gemm_128x128_bf16_in) |*p| p.deinit();
        if (self.inkling2_sdpa_verify_gqa_splitk) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_verify) |*p| p.deinit();
        if (self.moe_group_tokens_prefill_96) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w13_dirx_96) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w2_dirx_96) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w13_dirx_96) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w2_dirx_96) |*p| p.deinit();
        if (self.inkling2_sdpa_prefill_flash_64) |*p| p.deinit();
        if (self.message_gate_prep_down_f32) |*p| p.deinit();
        if (self.message_gate_prep_down_smallm_f32) |*p| p.deinit();
        if (self.quantize_bf16_to_q8_0) |*p| p.deinit();
        if (self.q8_0_gemm_8x32_f32) |*p| p.deinit();
        if (self.q4_0_gemm_8x32_f32) |*p| p.deinit();
        if (self.q8_0_gemm_fused3_8x32_f32) |*p| p.deinit();
        if (self.moe_group_tokens_v8) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w13_v8) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w2_v8) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w13_v8) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w2_v8) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w2_dirx_bf16out) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w2_dirx_bf16out) |*p| p.deinit();
        if (self.moe_weighted_reduce_bf16) |*p| p.deinit();
        if (self.bf16_gemm_fused4_128x128_bf16_in) |*p| p.deinit();
        if (self.short_conv_seq_fused_batched_spec) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_batched_spec) |*p| p.deinit();
        if (self.inkling2_sdpa_verify_gqa_splitk_batched) |*p| p.deinit();
        if (self.block_attn_residual_multi_bf16out) |*p| p.deinit();
        if (self.rms_norm_f32_to_bf16) |*p| p.deinit();
        if (self.moe_gather_bf16_to_half) |*p| p.deinit();
        if (self.moe_gather_bf16_to_bf16) |*p| p.deinit();
        if (self.bf16_gemv_multi_bf16in) |*p| p.deinit();
        if (self.bf16_gemv_fused4_multi_bf16in) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w13_v8_bf16in) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w13_v8_bf16in) |*p| p.deinit();
        if (self.bf16_gemm_64x64_bf16_in) |*p| p.deinit();
        if (self.bf16_gemm_bf16_in) |*p| p.deinit();
        if (self.bf16_gemm_fused4_bf16_in) |*p| p.deinit();
        if (self.inkling2_sdpa_prefill_flash_bf16out) |*p| p.deinit();
        if (self.embed_lookup_rms_norm_bf16out) |*p| p.deinit();
        if (self.embed_lookup_rms_norm_bf16out_a8g64) |*p| p.deinit();
        if (self.rms_norm_bf16_io) |*p| p.deinit();
        if (self.copy_bf16) |*p| p.deinit();
        if (self.copy_bf16_to_f32) |*p| p.deinit();
        if (self.block_attn_residual_multi_bf16_io) |*p| p.deinit();
        if (self.block_attn_residual_multi_bf16in) |*p| p.deinit();
        if (self.bf16_gemv_multi_bf16_io) |*p| p.deinit();
        if (self.bf16_gemv_fused4_multi_bf16_io) |*p| p.deinit();
        if (self.bf16_gemm_bf16_io) |*p| p.deinit();
        if (self.bf16_gemm_64x64_bf16_io) |*p| p.deinit();
        if (self.bf16_gemm_128x128_bf16_io) |*p| p.deinit();
        if (self.bf16_gemm_fused4_bf16_io) |*p| p.deinit();
        if (self.bf16_gemm_fused4_128x128_bf16_io) |*p| p.deinit();
        if (self.message_gate_prep_down_bf16in) |*p| p.deinit();
        if (self.message_gate_prep_down_smallm_bf16in) |*p| p.deinit();
        if (self.message_gate_combine_nax_bf16_io) |*p| p.deinit();
        if (self.prepare_qr_heads_posbuf_bf16_io) |*p| p.deinit();
        if (self.prepare_qr_heads_batched_bf16_io) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_bf16in) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_prefill_bf16in) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_verify_bf16in) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_batched_bf16in) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_batched_spec_bf16in) |*p| p.deinit();
        if (self.short_conv_seq_prefill_bf16_io) |*p| p.deinit();
        if (self.short_conv_seq_fused_bf16_io) |*p| p.deinit();
        if (self.short_conv_seq_fused_batched_bf16_io) |*p| p.deinit();
        if (self.moe_reduce8_short_conv_batched_bf16_io) |*p| p.deinit();
        if (self.short_conv_seq_fused_batched_spec_bf16_io) |*p| p.deinit();
        if (self.inkling2_sdpa_prefill_flash_bf16_io) |*p| p.deinit();
        if (self.inkling2_sdpa_prefill_flash_gqa_bf16out) |*p| p.deinit();
        if (self.inkling2_sdpa_prefill_flash_gqa_bf16_io) |*p| p.deinit();
        if (self.inkling2_sdpa_verify_gqa_splitk_bf16_io) |*p| p.deinit();
        if (self.inkling2_sdpa_verify_gqa_splitk_batched_bf16_io) |*p| p.deinit();
        if (self.inkling2_sdpa_decode_gqa_splitk_bf16_io) |*p| p.deinit();
        if (self.inkling2_sdpa_decode_gqa_splitk_batched_bf16_io) |*p| p.deinit();
        if (self.inkling2_sdpa_splitk_combine_bf16_io) |*p| p.deinit();
        if (self.moe_weighted_reduce_bf16_io) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w2_v8_bf16out) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w2_v8_bf16out) |*p| p.deinit();
        if (self.sconv_save_ckpts_bf16in) |*p| p.deinit();
        if (self.sconv_save_ckpts_f32in) |*p| p.deinit();
        if (self.short_conv_seq_fused_bf16_io_rb) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_bf16in_rb) |*p| p.deinit();
        if (self.kv_short_conv_prep_append_verify_bf16in_rb) |*p| p.deinit();
        if (self.bf16_gemv_smalln_m16_bf16in) |*p| p.deinit();
        if (self.moe_group_prefill_hist) |*p| p.deinit();
        if (self.moe_group_prefill_scan) |*p| p.deinit();
        if (self.moe_group_prefill_scatter) |*p| p.deinit();
        if (self.moe_group_tokens_v8_split) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w13_v8_lo_bf16in) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w13_v8_hi_bf16in) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w2_v8_lo_bf16out) |*p| p.deinit();
        if (self.nvfp4_moe_grouped_w2_v8_hi_bf16out) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w13_v8_lo_bf16in) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w13_v8_hi_bf16in) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w2_v8_lo_bf16out) |*p| p.deinit();
        if (self.mxfp8_moe_grouped_w2_v8_hi_bf16out) |*p| p.deinit();
        if (self.nvfp4_moe_gate_up_swiglu_bf16in) |*p| p.deinit();
        if (self.nvfp4_moe_down_combine_bf16out) |*p| p.deinit();
        if (self.mxfp8_moe_gate_up_swiglu_bf16in) |*p| p.deinit();
        if (self.mxfp8_moe_down_combine_bf16out) |*p| p.deinit();
        if (self.hint8) |*h8| h8.deinit();
        self.dspark_mix_taps.deinit();
        self.dspark_head_norm_rope.deinit();
        self.dspark_sdpa.deinit();
        self.dspark_swiglu.deinit();
        self.dspark_gate_up_swiglu.deinit();
        self.dspark_markov_pack.deinit();
        self.dspark_markov_pack_dev.deinit();
        self.dspark_markov_update.deinit();
        self.dspark_init_block.deinit();
        self.dspark_init_block_a8g64.deinit();
        self.lib.deinit();
    }

    pub fn encodeLinear(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        w_buf: *const Buffer,
        w_off: u64,
        bias_buf: ?*const Buffer,
        bias_off: u64,
        res_buf: ?*const Buffer,
        res_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        n: u32,
        k: u32,
        softcap: f32,
    ) MetalError!void {
        const params = LinearParams{
            .m = m,
            .n = n,
            .k = k,
            .has_bias = if (bias_buf != null) 1 else 0,
            .add_residual = if (res_buf != null) 1 else 0,
            .softcap = softcap,
        };
        const b_buf = bias_buf orelse w_buf;
        const b_off = if (bias_buf != null) bias_off else 0;
        const r_buf = res_buf orelse out_buf;
        const r_off = if (res_buf != null) res_off else 0;
        const bufs = [_]BufferBinding{
            .{ .buffer = x_buf, .offset = x_off, .index = 0 },
            .{ .buffer = w_buf, .offset = w_off, .index = 1 },
            .{ .buffer = b_buf, .offset = b_off, .index = 2 },
            .{ .buffer = r_buf, .offset = r_off, .index = 3 },
            .{ .buffer = out_buf, .offset = out_off, .index = 4 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearParams, &params, 5)};

        if (m == 1) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_linear_f32,
                .{ (n + 3) / 4, 1, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m <= 3 or (m <= 8 and (n < 256 or self.bf16_gemv_fused4_multi_f32 != null))) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemv_multi_f32,
                .{ (n + 3) / 4, 1, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m >= 256 and n >= 1024 and self.bf16_gemm_128x128_f32 != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_128x128_f32.?,
                .{ (n + 127) / 128, (m + 127) / 128, 1 },
                .{ 256, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m >= 64 and self.bf16_gemm_64x64_f32 != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_64x64_f32.?,
                .{ (n + 63) / 64, (m + 63) / 64, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_f32,
                .{ (n + 63) / 64, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        }
    }

    /// Converts `[m, k]` F32 activations to `[padded_m, k]` BF16, zero-padding rows `m..padded_m-1`.
    pub fn encodeF32ToBf16Pad(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        dst_buf: *const Buffer,
        dst_off: u64,
        m: u32,
        padded_m: u32,
        k: u32,
    ) void {
        const pipe = &(self.f32_to_bf16_pad orelse return);
        const params = PadBf16Params{ .m = m, .padded_m = padded_m, .k = k };
        const total: u64 = @as(u64, padded_m) * @as(u64, k);
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (total + 255) / 256, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = src_buf, .offset = src_off, .index = 0 },
                .{ .buffer = dst_buf, .offset = dst_off, .index = 1 },
            },
            &.{BytesBinding.fromValue(PadBf16Params, &params, 2)},
        );
    }

    /// Wave 6 native BF16-input `128x128` NAX GEMM for large prefill (`m >= 256, n >= 1024`).
    /// Caller must have converted `x` to `[m, k]` BF16 via `encodeF32ToBf16Pad(padded_m = m)`.
    pub fn encodeLinearBf16In128x128(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_bf16_buf: *const Buffer,
        x_bf16_off: u64,
        w_buf: *const Buffer,
        w_off: u64,
        bias_buf: ?*const Buffer,
        bias_off: u64,
        res_buf: ?*const Buffer,
        res_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        n: u32,
        k: u32,
        softcap: f32,
    ) void {
        const pipe = &(self.bf16_gemm_128x128_bf16_in orelse return);
        const params = LinearParams{
            .m = m,
            .n = n,
            .k = k,
            .has_bias = if (bias_buf != null) 1 else 0,
            .add_residual = if (res_buf != null) 1 else 0,
            .softcap = softcap,
        };
        const b_buf = bias_buf orelse w_buf;
        const b_off = if (bias_buf != null) bias_off else 0;
        const r_buf = res_buf orelse out_buf;
        const r_off = if (res_buf != null) res_off else 0;
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (n + 127) / 128, (m + 127) / 128, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = x_bf16_buf, .offset = x_bf16_off, .index = 0 },
                .{ .buffer = w_buf, .offset = w_off, .index = 1 },
                .{ .buffer = b_buf, .offset = b_off, .index = 2 },
                .{ .buffer = r_buf, .offset = r_off, .index = 3 },
                .{ .buffer = out_buf, .offset = out_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(LinearParams, &params, 5)},
        );
    }

    /// Wave 7 fused 4-output `128x128` BF16-input NAX GEMM for large prefill (`m >= 256`, e.g. Q+R+Gate+Sink).
    pub fn encodeLinearFused4Bf16In128x128(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_bf16_buf: *const Buffer,
        x_bf16_off: u64,
        w0_buf: *const Buffer,
        w0_off: u64,
        w1_buf: *const Buffer,
        w1_off: u64,
        w2_buf: *const Buffer,
        w2_off: u64,
        w3_buf: *const Buffer,
        w3_off: u64,
        out0_buf: *const Buffer,
        out0_off: u64,
        out1_buf: *const Buffer,
        out1_off: u64,
        out2_buf: *const Buffer,
        out2_off: u64,
        out3_buf: *const Buffer,
        out3_off: u64,
        m: u32,
        k: u32,
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
    ) void {
        const pipe = &(self.bf16_gemm_fused4_128x128_bf16_in orelse return);
        const t0: u64 = if (n0 > 0) (n0 + 127) / 128 else 0;
        const t1: u64 = if (n1 > 0) (n1 + 127) / 128 else 0;
        const t2: u64 = if (n2 > 0) (n2 + 127) / 128 else 0;
        const t3: u64 = if (n3 > 0) (n3 + 127) / 128 else 0;
        const total_tiles = t0 + t1 + t2 + t3;
        if (total_tiles == 0) return;
        const params = LinearFused4Params{
            .m = m,
            .k = k,
            .n0 = n0,
            .n1 = n1,
            .n2 = n2,
            .n3 = n3,
        };
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ total_tiles, (m + 127) / 128, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = x_bf16_buf, .offset = x_bf16_off, .index = 0 },
                .{ .buffer = w0_buf, .offset = w0_off, .index = 1 },
                .{ .buffer = w1_buf, .offset = w1_off, .index = 2 },
                .{ .buffer = w2_buf, .offset = w2_off, .index = 3 },
                .{ .buffer = w3_buf, .offset = w3_off, .index = 4 },
                .{ .buffer = out0_buf, .offset = out0_off, .index = 5 },
                .{ .buffer = out1_buf, .offset = out1_off, .index = 6 },
                .{ .buffer = out2_buf, .offset = out2_off, .index = 7 },
                .{ .buffer = out3_buf, .offset = out3_off, .index = 8 },
            },
            &.{BytesBinding.fromValue(LinearFused4Params, &params, 9)},
        );
    }

    /// Returns true if a Wave 8/10/11 native BF16-input linear kernel is available for `(m, n)`.
    pub fn hasBf16LinearForM(self: *const Inkling2KernelLib, m: u32, n: u32) bool {
        if (m == 0) return false;
        if (m <= 16 and n <= 256 and self.bf16_gemv_smalln_m16_bf16in != null) return true;
        const gemv_max_m: u32 = if (self.bf16_gemv_smalln_m16_bf16in != null) 16 else 8;
        if (m <= gemv_max_m) return self.bf16_gemv_multi_bf16in != null;
        if (m >= 256 and n >= 1024 and self.bf16_gemm_128x128_bf16_in != null) return true;
        if (m >= 64 and self.bf16_gemm_64x64_bf16_in != null) return true;
        if (m >= 256 and self.bf16_gemm_128x128_bf16_in != null) return true;
        return self.bf16_gemm_bf16_in != null;
    }

    /// Returns true if a Wave 8 native BF16-input fused-4 linear kernel is available for `m`.
    /// Always returns false for `m == 1` to preserve the tuned plain decode F32 path.
    pub fn hasBf16LinearFused4ForM(self: *const Inkling2KernelLib, m: u32) bool {
        if (m < 2) return false;
        if (m <= 8) return self.bf16_gemv_fused4_multi_bf16in != null;
        if (m >= 256 and self.bf16_gemm_fused4_128x128_bf16_in != null) return true;
        return self.bf16_gemm_fused4_bf16_in != null;
    }

    /// Wave 8 unified native BF16-input linear dispatcher across all `m >= 2`
    /// (`m=2..8` multi-GEMV, `m=9..63` 32x64 NAX, `m>=64` 64x64 NAX, `m>=256 & n>=1024` 128x128 NAX).
    pub fn encodeLinearBf16In(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_bf16_buf: *const Buffer,
        x_bf16_off: u64,
        w_buf: *const Buffer,
        w_off: u64,
        bias_buf: ?*const Buffer,
        bias_off: u64,
        res_buf: ?*const Buffer,
        res_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        n: u32,
        k: u32,
        softcap: f32,
    ) void {
        const params = LinearParams{
            .m = m,
            .n = n,
            .k = k,
            .has_bias = if (bias_buf != null) 1 else 0,
            .add_residual = if (res_buf != null) 1 else 0,
            .softcap = softcap,
        };
        const b_buf = bias_buf orelse w_buf;
        const b_off = if (bias_buf != null) bias_off else 0;
        const r_buf = res_buf orelse out_buf;
        const r_off = if (res_buf != null) res_off else 0;
        const bufs = [_]BufferBinding{
            .{ .buffer = x_bf16_buf, .offset = x_bf16_off, .index = 0 },
            .{ .buffer = w_buf, .offset = w_off, .index = 1 },
            .{ .buffer = b_buf, .offset = b_off, .index = 2 },
            .{ .buffer = r_buf, .offset = r_off, .index = 3 },
            .{ .buffer = out_buf, .offset = out_off, .index = 4 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearParams, &params, 5)};

        const gemv_max_m: u32 = if (self.bf16_gemv_smalln_m16_bf16in != null) 16 else 8;
        if (m <= 16 and n <= 256 and self.bf16_gemv_smalln_m16_bf16in != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemv_smalln_m16_bf16in.?,
                .{ n, 1, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m <= gemv_max_m and self.bf16_gemv_multi_bf16in != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemv_multi_bf16in.?,
                .{ (n + 3) / 4, 1, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m >= 256 and n >= 1024 and self.bf16_gemm_128x128_bf16_in != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_128x128_bf16_in.?,
                .{ (n + 127) / 128, (m + 127) / 128, 1 },
                .{ 256, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m >= 64 and self.bf16_gemm_64x64_bf16_in != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_64x64_bf16_in.?,
                .{ (n + 63) / 64, (m + 63) / 64, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m >= 256 and self.bf16_gemm_128x128_bf16_in != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_128x128_bf16_in.?,
                .{ (n + 127) / 128, (m + 127) / 128, 1 },
                .{ 256, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (self.bf16_gemm_bf16_in) |*pipe| {
            enc.dispatchThreadgroupsFast(
                pipe,
                .{ (n + 63) / 64, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        }
    }

    /// Wave 8 unified native BF16-input fused 4-output linear dispatcher across all `m >= 2`.
    pub fn encodeLinearFused4Bf16In(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_bf16_buf: *const Buffer,
        x_bf16_off: u64,
        w0_buf: *const Buffer,
        w0_off: u64,
        w1_buf: *const Buffer,
        w1_off: u64,
        w2_buf: *const Buffer,
        w2_off: u64,
        w3_buf: *const Buffer,
        w3_off: u64,
        out0_buf: *const Buffer,
        out0_off: u64,
        out1_buf: *const Buffer,
        out1_off: u64,
        out2_buf: *const Buffer,
        out2_off: u64,
        out3_buf: *const Buffer,
        out3_off: u64,
        m: u32,
        k: u32,
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
    ) void {
        if (m <= 8 and self.bf16_gemv_fused4_multi_bf16in != null) {
            const total_n = n0 + n1 + n2 + n3;
            if (total_n == 0) return;
            const params = LinearFused4Params{ .m = m, .k = k, .n0 = n0, .n1 = n1, .n2 = n2, .n3 = n3 };
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemv_fused4_multi_bf16in.?,
                .{ (total_n + 3) / 4, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = x_bf16_buf, .offset = x_bf16_off, .index = 0 },
                    .{ .buffer = w0_buf, .offset = w0_off, .index = 1 },
                    .{ .buffer = w1_buf, .offset = w1_off, .index = 2 },
                    .{ .buffer = w2_buf, .offset = w2_off, .index = 3 },
                    .{ .buffer = w3_buf, .offset = w3_off, .index = 4 },
                    .{ .buffer = out0_buf, .offset = out0_off, .index = 5 },
                    .{ .buffer = out1_buf, .offset = out1_off, .index = 6 },
                    .{ .buffer = out2_buf, .offset = out2_off, .index = 7 },
                    .{ .buffer = out3_buf, .offset = out3_off, .index = 8 },
                },
                &.{BytesBinding.fromValue(LinearFused4Params, &params, 9)},
            );
            return;
        }
        if (m >= 256 and self.bf16_gemm_fused4_128x128_bf16_in != null) {
            self.encodeLinearFused4Bf16In128x128(
                enc,
                x_bf16_buf,
                x_bf16_off,
                w0_buf,
                w0_off,
                w1_buf,
                w1_off,
                w2_buf,
                w2_off,
                w3_buf,
                w3_off,
                out0_buf,
                out0_off,
                out1_buf,
                out1_off,
                out2_buf,
                out2_off,
                out3_buf,
                out3_off,
                m,
                k,
                n0,
                n1,
                n2,
                n3,
            );
            return;
        }
        if (self.bf16_gemm_fused4_bf16_in) |*pipe| {
            const t0: u64 = if (n0 > 0) (n0 + 63) / 64 else 0;
            const t1: u64 = if (n1 > 0) (n1 + 63) / 64 else 0;
            const t2: u64 = if (n2 > 0) (n2 + 63) / 64 else 0;
            const t3: u64 = if (n3 > 0) (n3 + 63) / 64 else 0;
            const total_tiles = t0 + t1 + t2 + t3;
            if (total_tiles == 0) return;
            const params = LinearFused4Params{ .m = m, .k = k, .n0 = n0, .n1 = n1, .n2 = n2, .n3 = n3 };
            enc.dispatchThreadgroupsFast(
                pipe,
                .{ total_tiles, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = x_bf16_buf, .offset = x_bf16_off, .index = 0 },
                    .{ .buffer = w0_buf, .offset = w0_off, .index = 1 },
                    .{ .buffer = w1_buf, .offset = w1_off, .index = 2 },
                    .{ .buffer = w2_buf, .offset = w2_off, .index = 3 },
                    .{ .buffer = w3_buf, .offset = w3_off, .index = 4 },
                    .{ .buffer = out0_buf, .offset = out0_off, .index = 5 },
                    .{ .buffer = out1_buf, .offset = out1_off, .index = 6 },
                    .{ .buffer = out2_buf, .offset = out2_off, .index = 7 },
                    .{ .buffer = out3_buf, .offset = out3_off, .index = 8 },
                },
                &.{BytesBinding.fromValue(LinearFused4Params, &params, 9)},
            );
        }
    }

    /// Returns true if a Wave 9/10/11 end-to-end BF16-I/O linear kernel is available for `(m, n)`.
    pub fn hasBf16LinearIoForM(self: *const Inkling2KernelLib, m: u32, n: u32) bool {
        if (m == 0) return false;
        const gemv_max_m: u32 = if (self.bf16_gemv_smalln_m16_bf16in != null) 16 else 8;
        if (m <= gemv_max_m) return self.bf16_gemv_multi_bf16_io != null;
        if (m >= 256 and n >= 1024 and self.bf16_gemm_128x128_bf16_io != null) return true;
        if (m >= 64 and self.bf16_gemm_64x64_bf16_io != null) return true;
        if (m >= 256 and self.bf16_gemm_128x128_bf16_io != null) return true;
        return self.bf16_gemm_bf16_io != null;
    }

    /// Returns true if a Wave 9/10/11 end-to-end BF16-I/O fused-4 linear kernel is available for `m`.
    pub fn hasBf16LinearFused4IoForM(self: *const Inkling2KernelLib, m: u32) bool {
        if (m == 0) return false;
        const gemv_max_m: u32 = if (self.bf16_gemv_smalln_m16_bf16in != null) 16 else 8;
        if (m <= gemv_max_m) return self.bf16_gemv_fused4_multi_bf16_io != null;
        if (m >= 256 and self.bf16_gemm_fused4_128x128_bf16_io != null) return true;
        return self.bf16_gemm_fused4_bf16_io != null;
    }

    /// Wave 9 unified BF16-in / BF16-out linear dispatcher across all `m >= 2`.
    pub fn encodeLinearBf16Io(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_bf16_buf: *const Buffer,
        x_bf16_off: u64,
        w_buf: *const Buffer,
        w_off: u64,
        bias_buf: ?*const Buffer,
        bias_off: u64,
        res_bf16_buf: ?*const Buffer,
        res_bf16_off: u64,
        out_bf16_buf: *const Buffer,
        out_bf16_off: u64,
        m: u32,
        n: u32,
        k: u32,
        softcap: f32,
    ) void {
        const params = LinearParams{
            .m = m,
            .n = n,
            .k = k,
            .has_bias = if (bias_buf != null) 1 else 0,
            .add_residual = if (res_bf16_buf != null) 1 else 0,
            .softcap = softcap,
        };
        const b_buf = bias_buf orelse w_buf;
        const b_off = if (bias_buf != null) bias_off else 0;
        const r_buf = res_bf16_buf orelse out_bf16_buf;
        const r_off = if (res_bf16_buf != null) res_bf16_off else 0;
        const bufs = [_]BufferBinding{
            .{ .buffer = x_bf16_buf, .offset = x_bf16_off, .index = 0 },
            .{ .buffer = w_buf, .offset = w_off, .index = 1 },
            .{ .buffer = b_buf, .offset = b_off, .index = 2 },
            .{ .buffer = r_buf, .offset = r_off, .index = 3 },
            .{ .buffer = out_bf16_buf, .offset = out_bf16_off, .index = 4 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearParams, &params, 5)};

        const gemv_max_m: u32 = if (self.bf16_gemv_smalln_m16_bf16in != null) 16 else 8;
        if (m <= gemv_max_m and self.bf16_gemv_multi_bf16_io != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemv_multi_bf16_io.?,
                .{ (n + 3) / 4, 1, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m >= 256 and n >= 1024 and self.bf16_gemm_128x128_bf16_io != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_128x128_bf16_io.?,
                .{ (n + 127) / 128, (m + 127) / 128, 1 },
                .{ 256, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m >= 64 and self.bf16_gemm_64x64_bf16_io != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_64x64_bf16_io.?,
                .{ (n + 63) / 64, (m + 63) / 64, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (m >= 256 and self.bf16_gemm_128x128_bf16_io != null) {
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_128x128_bf16_io.?,
                .{ (n + 127) / 128, (m + 127) / 128, 1 },
                .{ 256, 1, 1 },
                &bufs,
                &bytes,
            );
        } else if (self.bf16_gemm_bf16_io) |*pipe| {
            enc.dispatchThreadgroupsFast(
                pipe,
                .{ (n + 63) / 64, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        }
    }

    /// Wave 9 unified BF16-in / BF16-out fused 4-output linear dispatcher across all `m >= 2`.
    pub fn encodeLinearFused4Bf16Io(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_bf16_buf: *const Buffer,
        x_bf16_off: u64,
        w0_buf: *const Buffer,
        w0_off: u64,
        w1_buf: *const Buffer,
        w1_off: u64,
        w2_buf: *const Buffer,
        w2_off: u64,
        w3_buf: *const Buffer,
        w3_off: u64,
        out0_bf16_buf: *const Buffer,
        out0_bf16_off: u64,
        out1_bf16_buf: *const Buffer,
        out1_bf16_off: u64,
        out2_bf16_buf: *const Buffer,
        out2_bf16_off: u64,
        out3_bf16_buf: *const Buffer,
        out3_bf16_off: u64,
        m: u32,
        k: u32,
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
    ) void {
        const params = LinearFused4Params{ .m = m, .k = k, .n0 = n0, .n1 = n1, .n2 = n2, .n3 = n3 };
        const bufs = [_]BufferBinding{
            .{ .buffer = x_bf16_buf, .offset = x_bf16_off, .index = 0 },
            .{ .buffer = w0_buf, .offset = w0_off, .index = 1 },
            .{ .buffer = w1_buf, .offset = w1_off, .index = 2 },
            .{ .buffer = w2_buf, .offset = w2_off, .index = 3 },
            .{ .buffer = w3_buf, .offset = w3_off, .index = 4 },
            .{ .buffer = out0_bf16_buf, .offset = out0_bf16_off, .index = 5 },
            .{ .buffer = out1_bf16_buf, .offset = out1_bf16_off, .index = 6 },
            .{ .buffer = out2_bf16_buf, .offset = out2_bf16_off, .index = 7 },
            .{ .buffer = out3_bf16_buf, .offset = out3_bf16_off, .index = 8 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearFused4Params, &params, 9)};

        const gemv_max_m: u32 = if (self.bf16_gemv_smalln_m16_bf16in != null) 16 else 8;
        if (m <= gemv_max_m and self.bf16_gemv_fused4_multi_bf16_io != null) {
            const total_n = n0 + n1 + n2 + n3;
            if (total_n == 0) return;
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemv_fused4_multi_bf16_io.?,
                .{ (total_n + 3) / 4, 1, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
            return;
        }
        if (m >= 256 and self.bf16_gemm_fused4_128x128_bf16_io != null) {
            const t0: u64 = if (n0 > 0) (n0 + 127) / 128 else 0;
            const t1: u64 = if (n1 > 0) (n1 + 127) / 128 else 0;
            const t2: u64 = if (n2 > 0) (n2 + 127) / 128 else 0;
            const t3: u64 = if (n3 > 0) (n3 + 127) / 128 else 0;
            const total_tiles = t0 + t1 + t2 + t3;
            if (total_tiles == 0) return;
            enc.dispatchThreadgroupsFast(
                &self.bf16_gemm_fused4_128x128_bf16_io.?,
                .{ total_tiles, (m + 127) / 128, 1 },
                .{ 256, 1, 1 },
                &bufs,
                &bytes,
            );
            return;
        }
        if (self.bf16_gemm_fused4_bf16_io) |*pipe| {
            const t0: u64 = if (n0 > 0) (n0 + 63) / 64 else 0;
            const t1: u64 = if (n1 > 0) (n1 + 63) / 64 else 0;
            const t2: u64 = if (n2 > 0) (n2 + 63) / 64 else 0;
            const t3: u64 = if (n3 > 0) (n3 + 63) / 64 else 0;
            const total_tiles = t0 + t1 + t2 + t3;
            if (total_tiles == 0) return;
            enc.dispatchThreadgroupsFast(
                pipe,
                .{ total_tiles, (m + 31) / 32, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
        }
    }

    /// BF16 linear projection + exact GELU activation.
    /// Uses Wave 5 fused `bf16_gemm_gelu_f32` (`64x128` NAX, GELU in registers) when loaded,
    /// falling back cleanly to `encodeLinear` + `vision_gelu_f32`.
    pub fn encodeLinearGelu(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        w_buf: *const Buffer,
        w_off: u64,
        bias_buf: ?*const Buffer,
        bias_off: u64,
        res_buf: ?*const Buffer,
        res_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        n: u32,
        k: u32,
    ) MetalError!void {
        if (self.bf16_gemm_gelu_f32) |*pipe| {
            const params = LinearParams{
                .m = m,
                .n = n,
                .k = k,
                .has_bias = if (bias_buf != null) 1 else 0,
                .add_residual = if (res_buf != null) 1 else 0,
                .softcap = 0.0,
            };
            const b_buf = bias_buf orelse w_buf;
            const b_off = if (bias_buf != null) bias_off else 0;
            const r_buf = res_buf orelse out_buf;
            const r_off = if (res_buf != null) res_off else 0;
            enc.dispatchThreadgroupsFast(
                pipe,
                .{ (n + 127) / 128, (m + 63) / 64, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                    .{ .buffer = w_buf, .offset = w_off, .index = 1 },
                    .{ .buffer = b_buf, .offset = b_off, .index = 2 },
                    .{ .buffer = r_buf, .offset = r_off, .index = 3 },
                    .{ .buffer = out_buf, .offset = out_off, .index = 4 },
                },
                &.{BytesBinding.fromValue(LinearParams, &params, 5)},
            );
            return;
        }
        try self.encodeLinear(enc, x_buf, x_off, w_buf, w_off, bias_buf, bias_off, res_buf, res_off, out_buf, out_off, m, n, k, 0.0);
        enc.memoryBarrier();
        const gp = ElemParams{ .count = m * n };
        enc.dispatchThreadsFast(
            &self.vision_gelu_f32,
            .{ @as(u64, m) * n, 1, 1 },
            .{ 256, 1, 1 },
            &.{.{ .buffer = out_buf, .offset = out_off, .index = 0 }},
            &.{BytesBinding.fromValue(ElemParams, &gp, 1)},
        );
    }

    /// Fuses up to 4 BF16 projections sharing input `x` into a single dispatch (zero-copy mmap safe).
    /// - `m == 1`: dispatches `bf16_linear_fused4_f32`.
    /// - `m >= 2`: dispatches Wave 5 NAX `bf16_gemm_fused4_f32` when available (reading `x` ONCE
    ///   across up to 4 outputs), or cleanly falls back to concurrent `encodeLinear` calls.
    /// Set unused `n_i = 0` (caller may pass valid dummy buffer/offset for unused slots).
    pub fn encodeLinearFused4(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        w0_buf: *const Buffer,
        w0_off: u64,
        w1_buf: *const Buffer,
        w1_off: u64,
        w2_buf: *const Buffer,
        w2_off: u64,
        w3_buf: *const Buffer,
        w3_off: u64,
        out0_buf: *const Buffer,
        out0_off: u64,
        out1_buf: *const Buffer,
        out1_off: u64,
        out2_buf: *const Buffer,
        out2_off: u64,
        out3_buf: *const Buffer,
        out3_off: u64,
        m: u32,
        k: u32,
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
    ) void {
        const params = LinearFused4Params{
            .m = m,
            .k = k,
            .n0 = n0,
            .n1 = n1,
            .n2 = n2,
            .n3 = n3,
        };
        const bufs = [_]BufferBinding{
            .{ .buffer = x_buf, .offset = x_off, .index = 0 },
            .{ .buffer = w0_buf, .offset = w0_off, .index = 1 },
            .{ .buffer = w1_buf, .offset = w1_off, .index = 2 },
            .{ .buffer = w2_buf, .offset = w2_off, .index = 3 },
            .{ .buffer = w3_buf, .offset = w3_off, .index = 4 },
            .{ .buffer = out0_buf, .offset = out0_off, .index = 5 },
            .{ .buffer = out1_buf, .offset = out1_off, .index = 6 },
            .{ .buffer = out2_buf, .offset = out2_off, .index = 7 },
            .{ .buffer = out3_buf, .offset = out3_off, .index = 8 },
        };
        const bytes = [_]BytesBinding{BytesBinding.fromValue(LinearFused4Params, &params, 9)};

        if (m == 1) {
            const total_n = n0 + n1 + n2 + n3;
            enc.dispatchThreadgroupsFast(
                &self.bf16_linear_fused4_f32,
                .{ (total_n + 3) / 4, 1, 1 },
                .{ 128, 1, 1 },
                &bufs,
                &bytes,
            );
            return;
        }

        if (m <= 8 and self.bf16_gemv_fused4_multi_f32 != null) {
            const total_n = n0 + n1 + n2 + n3;
            if (total_n > 0) {
                enc.dispatchThreadgroupsFast(
                    &self.bf16_gemv_fused4_multi_f32.?,
                    .{ (total_n + 3) / 4, 1, 1 },
                    .{ 128, 1, 1 },
                    &bufs,
                    &bytes,
                );
            }
            return;
        }

        if (self.bf16_gemm_fused4_f32) |*pipe| {
            const t0: u64 = if (n0 > 0) (n0 + 63) / 64 else 0;
            const t1: u64 = if (n1 > 0) (n1 + 63) / 64 else 0;
            const t2: u64 = if (n2 > 0) (n2 + 63) / 64 else 0;
            const t3: u64 = if (n3 > 0) (n3 + 63) / 64 else 0;
            const total_tiles = t0 + t1 + t2 + t3;
            if (total_tiles > 0) {
                enc.dispatchThreadgroupsFast(
                    pipe,
                    .{ total_tiles, (m + 31) / 32, 1 },
                    .{ 128, 1, 1 },
                    &bufs,
                    &bytes,
                );
            }
            return;
        }

        // Clean fallback when Wave 5 `bf16_gemm_fused4_f32` PSO is not loaded
        if (n0 > 0) self.encodeLinear(enc, x_buf, x_off, w0_buf, w0_off, null, 0, null, 0, out0_buf, out0_off, m, n0, k, 0.0) catch unreachable;
        if (n1 > 0) self.encodeLinear(enc, x_buf, x_off, w1_buf, w1_off, null, 0, null, 0, out1_buf, out1_off, m, n1, k, 0.0) catch unreachable;
        if (n2 > 0) self.encodeLinear(enc, x_buf, x_off, w2_buf, w2_off, null, 0, null, 0, out2_buf, out2_off, m, n2, k, 0.0) catch unreachable;
        if (n3 > 0) self.encodeLinear(enc, x_buf, x_off, w3_buf, w3_off, null, 0, null, 0, out3_buf, out3_off, m, n3, k, 0.0) catch unreachable;
    }

    /// 2-stage fused BF16 unembed + GPU argmax (skips softcap and full-vocab logits write).
    /// Note: caller must ensure concurrent encoder has a barrier after this before CPU reads `out_ids`.
    pub fn encodeUnembedArgmax(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        w_buf: *const Buffer,
        w_off: u64,
        partial_vals_buf: *const Buffer,
        partial_vals_off: u64,
        partial_ids_buf: *const Buffer,
        partial_ids_off: u64,
        partial_flags_buf: *const Buffer,
        partial_flags_off: u64,
        out_ids_buf: *const Buffer,
        out_ids_off: u64,
        out_vals_buf: *const Buffer,
        out_vals_off: u64,
        out_flags_buf: *const Buffer,
        out_flags_off: u64,
        m: u32,
        vocab_size: u32,
        k: u32,
        out_tok_offset: u32,
    ) void {
        const num_tgs: u32 = (vocab_size + 63) / 64;
        const stage1_y: u64 = if (m >= 2 and m <= 16) 1 else m;
        const params = UnembedArgmaxParams{
            .m = m,
            .vocab_size = vocab_size,
            .k = k,
            .num_tgs_per_row = num_tgs,
            .out_tok_offset = out_tok_offset,
        };
        enc.dispatchThreadgroupsFast(
            &self.bf16_unembed_argmax_stage1,
            .{ num_tgs, stage1_y, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = w_buf, .offset = w_off, .index = 1 },
                .{ .buffer = partial_vals_buf, .offset = partial_vals_off, .index = 2 },
                .{ .buffer = partial_ids_buf, .offset = partial_ids_off, .index = 3 },
                .{ .buffer = partial_flags_buf, .offset = partial_flags_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(UnembedArgmaxParams, &params, 5)},
        );
        enc.memoryBarrier();
        enc.dispatchThreadgroupsFast(
            &self.bf16_unembed_argmax_stage2,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = partial_vals_buf, .offset = partial_vals_off, .index = 0 },
                .{ .buffer = partial_ids_buf, .offset = partial_ids_off, .index = 1 },
                .{ .buffer = partial_flags_buf, .offset = partial_flags_off, .index = 2 },
                .{ .buffer = out_ids_buf, .offset = out_ids_off, .index = 3 },
                .{ .buffer = out_vals_buf, .offset = out_vals_off, .index = 4 },
                .{ .buffer = out_flags_buf, .offset = out_flags_off, .index = 5 },
            },
            &.{BytesBinding.fromValue(UnembedArgmaxParams, &params, 6)},
        );
    }

    /// 2-stage fused BF16 unembed + GPU argmax using native BF16-input GEMV/NAX for `1 <= m <= 16`
    /// (`f32_to_bf16_pad` -> `bf16_unembed_argmax_stage1_bf16` -> `stage2`), falling back cleanly
    /// to `encodeUnembedArgmax` when the optional PSOs are not loaded.
    pub fn encodeUnembedArgmaxWithBf16Scratch(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        x_bf16_scratch_buf: *const Buffer,
        x_bf16_scratch_off: u64,
        w_buf: *const Buffer,
        w_off: u64,
        partial_vals_buf: *const Buffer,
        partial_vals_off: u64,
        partial_ids_buf: *const Buffer,
        partial_ids_off: u64,
        partial_flags_buf: *const Buffer,
        partial_flags_off: u64,
        out_ids_buf: *const Buffer,
        out_ids_off: u64,
        out_vals_buf: *const Buffer,
        out_vals_off: u64,
        out_flags_buf: *const Buffer,
        out_flags_off: u64,
        m: u32,
        vocab_size: u32,
        k: u32,
        out_tok_offset: u32,
    ) void {
        if (m >= 1 and m <= 16 and self.f32_to_bf16_pad != null and self.bf16_unembed_argmax_stage1_bf16 != null) {
            const padded_m: u32 = if (m <= 8) 8 else 16;
            self.encodeF32ToBf16Pad(enc, x_buf, x_off, x_bf16_scratch_buf, x_bf16_scratch_off, m, padded_m, k);
            enc.memoryBarrier();

            const num_tgs: u32 = (vocab_size + 63) / 64;
            const params = UnembedArgmaxParams{
                .m = m,
                .vocab_size = vocab_size,
                .k = k,
                .num_tgs_per_row = num_tgs,
                .out_tok_offset = out_tok_offset,
            };
            enc.dispatchThreadgroupsFast(
                &self.bf16_unembed_argmax_stage1_bf16.?,
                .{ num_tgs, 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    .{ .buffer = x_bf16_scratch_buf, .offset = x_bf16_scratch_off, .index = 0 },
                    .{ .buffer = w_buf, .offset = w_off, .index = 1 },
                    .{ .buffer = partial_vals_buf, .offset = partial_vals_off, .index = 2 },
                    .{ .buffer = partial_ids_buf, .offset = partial_ids_off, .index = 3 },
                    .{ .buffer = partial_flags_buf, .offset = partial_flags_off, .index = 4 },
                },
                &.{BytesBinding.fromValue(UnembedArgmaxParams, &params, 5)},
            );
            enc.memoryBarrier();
            enc.dispatchThreadgroupsFast(
                &self.bf16_unembed_argmax_stage2,
                .{ m, 1, 1 },
                .{ 256, 1, 1 },
                &.{
                    .{ .buffer = partial_vals_buf, .offset = partial_vals_off, .index = 0 },
                    .{ .buffer = partial_ids_buf, .offset = partial_ids_off, .index = 1 },
                    .{ .buffer = partial_flags_buf, .offset = partial_flags_off, .index = 2 },
                    .{ .buffer = out_ids_buf, .offset = out_ids_off, .index = 3 },
                    .{ .buffer = out_vals_buf, .offset = out_vals_off, .index = 4 },
                    .{ .buffer = out_flags_buf, .offset = out_flags_off, .index = 5 },
                },
                &.{BytesBinding.fromValue(UnembedArgmaxParams, &params, 6)},
            );
            return;
        }
        self.encodeUnembedArgmax(
            enc,
            x_buf,
            x_off,
            w_buf,
            w_off,
            partial_vals_buf,
            partial_vals_off,
            partial_ids_buf,
            partial_ids_off,
            partial_flags_buf,
            partial_flags_off,
            out_ids_buf,
            out_ids_off,
            out_vals_buf,
            out_vals_off,
            out_flags_buf,
            out_flags_off,
            m,
            vocab_size,
            k,
            out_tok_offset,
        );
    }

    /// Quantizes `[rows, k]` BF16 weights on GPU to group-32 symmetric Q8_0 (`q8_packed [rows, k]` i8 +
    /// `q8_scales [rows, k/32]` f16/u16). Requires `quantize_bf16_to_q8_0 != null` and `k % 32 == 0`.
    pub fn encodeQuantizeBf16ToQ8_0(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        weight_bf16_buf: *const Buffer,
        weight_bf16_off: u64,
        q8_packed_buf: *const Buffer,
        q8_packed_off: u64,
        q8_scales_buf: *const Buffer,
        q8_scales_off: u64,
        rows: u32,
        k: u32,
    ) void {
        const pipe = &(self.quantize_bf16_to_q8_0 orelse return);
        const params = QuantQ4Params{ .rows = rows, .k = k };
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (rows + 3) / 4, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = weight_bf16_buf, .offset = weight_bf16_off, .index = 0 },
                .{ .buffer = q8_packed_buf, .offset = q8_packed_off, .index = 1 },
                .{ .buffer = q8_scales_buf, .offset = q8_scales_off, .index = 2 },
            },
            &.{BytesBinding.fromValue(QuantQ4Params, &params, 3)},
        );
    }

    /// High-occupancy double-buffered `8x32x64` NAX Q8_0 GEMM (`m <= 8`, optional fused residual).
    pub fn encodeQ8_0Gemm8x32(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        q8_packed_buf: *const Buffer,
        q8_packed_off: u64,
        q8_scales_buf: *const Buffer,
        q8_scales_off: u64,
        res_buf: ?*const Buffer,
        res_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        n: u32,
        k: u32,
    ) void {
        const pipe = &(self.q8_0_gemm_8x32_f32 orelse return);
        const params = LinearParams{
            .m = m,
            .n = n,
            .k = k,
            .has_bias = 0,
            .add_residual = if (res_buf != null) 1 else 0,
            .softcap = 0.0,
        };
        const r_buf = res_buf orelse out_buf;
        const r_off = if (res_buf != null) res_off else 0;
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (n + 31) / 32, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = q8_packed_buf, .offset = q8_packed_off, .index = 1 },
                .{ .buffer = q8_scales_buf, .offset = q8_scales_off, .index = 2 },
                .{ .buffer = r_buf, .offset = r_off, .index = 3 },
                .{ .buffer = out_buf, .offset = out_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(LinearParams, &params, 5)},
        );
    }

    /// High-occupancy double-buffered `8x32x64` NAX Q4_0 GEMM (`m <= 8`, optional fused residual).
    pub fn encodeQ4_0Gemm8x32(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        q4_packed_buf: *const Buffer,
        q4_packed_off: u64,
        q4_scales_buf: *const Buffer,
        q4_scales_off: u64,
        res_buf: ?*const Buffer,
        res_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        n: u32,
        k: u32,
    ) void {
        const pipe = &(self.q4_0_gemm_8x32_f32 orelse return);
        const params = LinearParams{
            .m = m,
            .n = n,
            .k = k,
            .has_bias = 0,
            .add_residual = if (res_buf != null) 1 else 0,
            .softcap = 0.0,
        };
        const r_buf = res_buf orelse out_buf;
        const r_off = if (res_buf != null) res_off else 0;
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (n + 31) / 32, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = q4_packed_buf, .offset = q4_packed_off, .index = 1 },
                .{ .buffer = q4_scales_buf, .offset = q4_scales_off, .index = 2 },
                .{ .buffer = r_buf, .offset = r_off, .index = 3 },
                .{ .buffer = out_buf, .offset = out_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(LinearParams, &params, 5)},
        );
    }

    /// Fuses up to 3 Q8_0 `8x32` NAX projections sharing input `x` (`m <= 8`, e.g. DSpark Q+K+V or Gate+Up).
    pub fn encodeQ8_0GemmFused3_8x32(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        q0_buf: *const Buffer,
        q0_off: u64,
        s0_buf: *const Buffer,
        s0_off: u64,
        q1_buf: *const Buffer,
        q1_off: u64,
        s1_buf: *const Buffer,
        s1_off: u64,
        q2_buf: *const Buffer,
        q2_off: u64,
        s2_buf: *const Buffer,
        s2_off: u64,
        out0_buf: *const Buffer,
        out0_off: u64,
        out1_buf: *const Buffer,
        out1_off: u64,
        out2_buf: *const Buffer,
        out2_off: u64,
        m: u32,
        k: u32,
        n0: u32,
        n1: u32,
        n2: u32,
    ) void {
        const pipe = &(self.q8_0_gemm_fused3_8x32_f32 orelse return);
        const t0: u64 = if (n0 > 0) (n0 + 31) / 32 else 0;
        const t1: u64 = if (n1 > 0) (n1 + 31) / 32 else 0;
        const t2: u64 = if (n2 > 0) (n2 + 31) / 32 else 0;
        const total_tiles = t0 + t1 + t2;
        if (total_tiles == 0) return;
        const params = LinearFused4Params{
            .m = m,
            .k = k,
            .n0 = n0,
            .n1 = n1,
            .n2 = n2,
            .n3 = 0,
        };
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ total_tiles, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = q0_buf, .offset = q0_off, .index = 1 },
                .{ .buffer = s0_buf, .offset = s0_off, .index = 2 },
                .{ .buffer = q1_buf, .offset = q1_off, .index = 3 },
                .{ .buffer = s1_buf, .offset = s1_off, .index = 4 },
                .{ .buffer = q2_buf, .offset = q2_off, .index = 5 },
                .{ .buffer = s2_buf, .offset = s2_off, .index = 6 },
                .{ .buffer = out0_buf, .offset = out0_off, .index = 7 },
                .{ .buffer = out1_buf, .offset = out1_off, .index = 8 },
                .{ .buffer = out2_buf, .offset = out2_off, .index = 9 },
            },
            &.{BytesBinding.fromValue(LinearFused4Params, &params, 10)},
        );
    }

    /// Quantizes `[rows, k]` BF16 weights on GPU to group-32 Q4_0 (`q4_packed [rows, k/2]` u8 +
    /// `q4_scales [rows, k/32]` f16/u16). Requires `quantize_bf16_to_q4_0 != null` and `k % 32 == 0`.
    pub fn encodeQuantizeBf16ToQ4_0(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        weight_bf16_buf: *const Buffer,
        weight_bf16_off: u64,
        q4_packed_buf: *const Buffer,
        q4_packed_off: u64,
        q4_scales_buf: *const Buffer,
        q4_scales_off: u64,
        rows: u32,
        k: u32,
    ) void {
        const pipe = &(self.quantize_bf16_to_q4_0 orelse return);
        const params = QuantQ4Params{ .rows = rows, .k = k };
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (rows + 3) / 4, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = weight_bf16_buf, .offset = weight_bf16_off, .index = 0 },
                .{ .buffer = q4_packed_buf, .offset = q4_packed_off, .index = 1 },
                .{ .buffer = q4_scales_buf, .offset = q4_scales_off, .index = 2 },
            },
            &.{BytesBinding.fromValue(QuantQ4Params, &params, 3)},
        );
    }

    /// 2-stage fused Q4_0 draft-only unembed + GPU argmax (`~0.43 ms/tok` vs `~1.7 ms/tok` BF16).
    /// Reuses `bf16_unembed_argmax_stage2` and `UnembedArgmaxParams`.
    pub fn encodeQ4_0UnembedArgmax(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        q4_packed_buf: *const Buffer,
        q4_packed_off: u64,
        q4_scales_buf: *const Buffer,
        q4_scales_off: u64,
        partial_vals_buf: *const Buffer,
        partial_vals_off: u64,
        partial_ids_buf: *const Buffer,
        partial_ids_off: u64,
        partial_flags_buf: *const Buffer,
        partial_flags_off: u64,
        out_ids_buf: *const Buffer,
        out_ids_off: u64,
        out_vals_buf: *const Buffer,
        out_vals_off: u64,
        out_flags_buf: *const Buffer,
        out_flags_off: u64,
        m: u32,
        vocab_size: u32,
        k: u32,
        out_tok_offset: u32,
    ) void {
        const pipe = &(self.q4_0_unembed_argmax_stage1 orelse return);
        const num_tgs: u32 = (vocab_size + 63) / 64;
        const params = UnembedArgmaxParams{
            .m = m,
            .vocab_size = vocab_size,
            .k = k,
            .num_tgs_per_row = num_tgs,
            .out_tok_offset = out_tok_offset,
        };
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ num_tgs, m, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = q4_packed_buf, .offset = q4_packed_off, .index = 1 },
                .{ .buffer = q4_scales_buf, .offset = q4_scales_off, .index = 2 },
                .{ .buffer = partial_vals_buf, .offset = partial_vals_off, .index = 3 },
                .{ .buffer = partial_ids_buf, .offset = partial_ids_off, .index = 4 },
                .{ .buffer = partial_flags_buf, .offset = partial_flags_off, .index = 5 },
            },
            &.{BytesBinding.fromValue(UnembedArgmaxParams, &params, 6)},
        );
        enc.memoryBarrier();
        enc.dispatchThreadgroupsFast(
            &self.bf16_unembed_argmax_stage2,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = partial_vals_buf, .offset = partial_vals_off, .index = 0 },
                .{ .buffer = partial_ids_buf, .offset = partial_ids_off, .index = 1 },
                .{ .buffer = partial_flags_buf, .offset = partial_flags_off, .index = 2 },
                .{ .buffer = out_ids_buf, .offset = out_ids_off, .index = 3 },
                .{ .buffer = out_vals_buf, .offset = out_vals_off, .index = 4 },
                .{ .buffer = out_flags_buf, .offset = out_flags_off, .index = 5 },
            },
            &.{BytesBinding.fromValue(UnembedArgmaxParams, &params, 6)},
        );
    }

    pub fn encodeArgmaxRows(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        logits_buf: *const Buffer,
        logits_off: u64,
        out_ids_buf: *const Buffer,
        out_ids_off: u64,
        out_vals_buf: *const Buffer,
        out_vals_off: u64,
        out_flags_buf: *const Buffer,
        out_flags_off: u64,
        m: u32,
        vocab_size: u32,
        out_offset: u32,
    ) void {
        const params = ArgmaxRowsParams{
            .m = m,
            .vocab_size = vocab_size,
            .out_offset = out_offset,
        };
        enc.dispatchThreadgroupsFast(
            &self.argmax_rows_f32,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = logits_buf, .offset = logits_off, .index = 0 },
                .{ .buffer = out_ids_buf, .offset = out_ids_off, .index = 1 },
                .{ .buffer = out_vals_buf, .offset = out_vals_off, .index = 2 },
                .{ .buffer = out_flags_buf, .offset = out_flags_off, .index = 3 },
            },
            &.{BytesBinding.fromValue(ArgmaxRowsParams, &params, 4)},
        );
    }

    pub fn encodeTopkSumexpRows(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        logits_buf: *const Buffer,
        logits_off: u64,
        topk_ids_buf: *const Buffer,
        topk_ids_off: u64,
        topk_vals_buf: *const Buffer,
        topk_vals_off: u64,
        topk_flags_buf: *const Buffer,
        topk_flags_off: u64,
        topk_sum_exp_buf: *const Buffer,
        topk_sum_exp_off: u64,
        m: u32,
        vocab_size: u32,
        top_k: u32,
        inv_temp: f32,
    ) void {
        const params = TopkSumexpParams{
            .m = m,
            .vocab_size = vocab_size,
            .top_k = top_k,
            .inv_temp = inv_temp,
        };
        enc.dispatchThreadgroupsFast(
            &self.topk_sumexp_rows_f32,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = logits_buf, .offset = logits_off, .index = 0 },
                .{ .buffer = topk_ids_buf, .offset = topk_ids_off, .index = 1 },
                .{ .buffer = topk_vals_buf, .offset = topk_vals_off, .index = 2 },
                .{ .buffer = topk_flags_buf, .offset = topk_flags_off, .index = 3 },
                .{ .buffer = topk_sum_exp_buf, .offset = topk_sum_exp_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(TopkSumexpParams, &params, 5)},
        );
    }

    pub fn encodeDSparkGateUpSwiglu(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        gate_w_buf: *const Buffer,
        gate_w_off: u64,
        up_w_buf: *const Buffer,
        up_w_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        inter: u32,
        k: u32,
    ) void {
        const params = DSparkGateUpParams{
            .m = m,
            .inter = inter,
            .k = k,
        };
        enc.dispatchThreadgroupsFast(
            &self.dspark_gate_up_swiglu,
            .{ (inter + 3) / 4, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = gate_w_buf, .offset = gate_w_off, .index = 1 },
                .{ .buffer = up_w_buf, .offset = up_w_off, .index = 2 },
                .{ .buffer = out_buf, .offset = out_off, .index = 3 },
            },
            &.{BytesBinding.fromValue(DSparkGateUpParams, &params, 4)},
        );
    }

    pub fn encodeDSparkMarkovPackDev(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        state_buf: *const Buffer,
        state_off: u64,
        markov_w1_buf: *const Buffer,
        markov_w1_off: u64,
        row_buf: *const Buffer,
        row_off: u64,
        newest_buf: *const Buffer,
        newest_off: u64,
        tok_buf: *const Buffer,
        tok_off: u64,
        fed_buf: *const Buffer,
        fed_off: u64,
        rank: u32,
        hidden: u32,
        tok_index: u32,
        reset_state: bool,
    ) void {
        const total: u64 = 2 * @as(u64, rank) + 2 * @as(u64, hidden);
        const params = DSparkMarkovDevParams{
            .rank = rank,
            .hidden = hidden,
            .tok_index = tok_index,
            .reset_state = if (reset_state) 1 else 0,
        };
        enc.dispatchThreadsFast(
            &self.dspark_markov_pack_dev,
            .{ total, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = state_buf, .offset = state_off, .index = 0 },
                .{ .buffer = markov_w1_buf, .offset = markov_w1_off, .index = 1 },
                .{ .buffer = row_buf, .offset = row_off, .index = 2 },
                .{ .buffer = newest_buf, .offset = newest_off, .index = 3 },
                .{ .buffer = tok_buf, .offset = tok_off, .index = 4 },
                .{ .buffer = fed_buf, .offset = fed_off, .index = 5 },
            },
            &.{BytesBinding.fromValue(DSparkMarkovDevParams, &params, 6)},
        );
    }

    pub fn encodeRmsNorm(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        w_buf: ?*const Buffer,
        w_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        m: u32,
        dim: u32,
        eps: f32,
    ) MetalError!void {
        const params = RmsNormParams{
            .m = m,
            .dim = dim,
            .has_weight = if (w_buf != null) 1 else 0,
            .eps = eps,
        };
        enc.dispatchThreadgroupsFast(
            &self.rms_norm_f32,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = w_buf orelse x_buf, .offset = if (w_buf != null) w_off else 0, .index = 1 },
                .{ .buffer = out_buf, .offset = out_off, .index = 2 },
            },
            &.{BytesBinding.fromValue(RmsNormParams, &params, 3)},
        );
    }

    /// Wave 8 RMSNorm writing native BF16 (`[m, dim]` bfloat16) directly to `out_buf`.
    pub fn encodeRmsNormToBf16(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_buf: *const Buffer,
        x_off: u64,
        w_buf: ?*const Buffer,
        w_off: u64,
        out_bf16_buf: *const Buffer,
        out_bf16_off: u64,
        m: u32,
        dim: u32,
        eps: f32,
    ) void {
        const pipe = &(self.rms_norm_f32_to_bf16 orelse return);
        const params = RmsNormParams{
            .m = m,
            .dim = dim,
            .has_weight = if (w_buf != null) 1 else 0,
            .eps = eps,
        };
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = w_buf orelse x_buf, .offset = if (w_buf != null) w_off else 0, .index = 1 },
                .{ .buffer = out_bf16_buf, .offset = out_bf16_off, .index = 2 },
            },
            &.{BytesBinding.fromValue(RmsNormParams, &params, 3)},
        );
    }

    /// Wave 9 end-to-end BF16 RMSNorm (`[m, dim]` BF16 -> `[m, dim]` BF16).
    pub fn encodeRmsNormBf16Io(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        x_bf16_buf: *const Buffer,
        x_bf16_off: u64,
        w_buf: ?*const Buffer,
        w_off: u64,
        out_bf16_buf: *const Buffer,
        out_bf16_off: u64,
        m: u32,
        dim: u32,
        eps: f32,
    ) void {
        const pipe = &(self.rms_norm_bf16_io orelse return);
        const params = RmsNormParams{
            .m = m,
            .dim = dim,
            .has_weight = if (w_buf != null) 1 else 0,
            .eps = eps,
        };
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = x_bf16_buf, .offset = x_bf16_off, .index = 0 },
                .{ .buffer = w_buf orelse x_bf16_buf, .offset = if (w_buf != null) w_off else 0, .index = 1 },
                .{ .buffer = out_bf16_buf, .offset = out_bf16_off, .index = 2 },
            },
            &.{BytesBinding.fromValue(RmsNormParams, &params, 3)},
        );
    }

    pub fn encodeBlockAttnResidual(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        blocks_buf: *const Buffer,
        blocks_off: u64,
        partial_buf: ?*const Buffer,
        partial_off: u64,
        queries_buf: *const Buffer,
        queries_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        params: BlockAttnResParams,
    ) MetalError!void {
        enc.dispatchThreadgroupsFast(
            &self.block_attn_residual,
            .{ params.m, params.num_queries, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = blocks_buf, .offset = blocks_off, .index = 0 },
                .{ .buffer = partial_buf orelse blocks_buf, .offset = if (partial_buf != null) partial_off else 0, .index = 1 },
                .{ .buffer = queries_buf, .offset = queries_off, .index = 2 },
                .{ .buffer = out_buf, .offset = out_off, .index = 3 },
            },
            &.{BytesBinding.fromValue(BlockAttnResParams, &params, 4)},
        );
    }

    pub fn encodeBlockAttnResidualMulti(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        blocks_buf: *const Buffer,
        blocks_off: u64,
        partial_buf: ?*const Buffer,
        partial_off: u64,
        queries_buf: *const Buffer,
        queries_off: u64,
        norm_w_buf: ?*const Buffer,
        norm_w_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        params: BlockAttnResMultiParams,
    ) void {
        enc.dispatchThreadgroupsFast(
            &self.block_attn_residual_multi,
            .{ params.m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = blocks_buf, .offset = blocks_off, .index = 0 },
                .{ .buffer = partial_buf orelse blocks_buf, .offset = if (partial_buf != null) partial_off else 0, .index = 1 },
                .{ .buffer = queries_buf, .offset = queries_off, .index = 2 },
                .{ .buffer = norm_w_buf orelse queries_buf, .offset = if (norm_w_buf != null) norm_w_off else 0, .index = 3 },
                .{ .buffer = out_buf, .offset = out_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(BlockAttnResMultiParams, &params, 5)},
        );
    }

    /// Wave 8 fused BlockAttnResidualMulti + RMSNorm writing native BF16 directly to `out_bf16_buf`
    /// (`m * dim * 2` bytes per query).
    pub fn encodeBlockAttnResidualMultiBf16Out(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        blocks_buf: *const Buffer,
        blocks_off: u64,
        partial_buf: ?*const Buffer,
        partial_off: u64,
        queries_buf: *const Buffer,
        queries_off: u64,
        norm_w_buf: ?*const Buffer,
        norm_w_off: u64,
        out_bf16_buf: *const Buffer,
        out_bf16_off: u64,
        params: BlockAttnResMultiParams,
    ) void {
        const pipe = &(self.block_attn_residual_multi_bf16out orelse return);
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ params.m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = blocks_buf, .offset = blocks_off, .index = 0 },
                .{ .buffer = partial_buf orelse blocks_buf, .offset = if (partial_buf != null) partial_off else 0, .index = 1 },
                .{ .buffer = queries_buf, .offset = queries_off, .index = 2 },
                .{ .buffer = norm_w_buf orelse queries_buf, .offset = if (norm_w_buf != null) norm_w_off else 0, .index = 3 },
                .{ .buffer = out_bf16_buf, .offset = out_bf16_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(BlockAttnResMultiParams, &params, 5)},
        );
    }

    /// Wave 9 end-to-end BF16 BlockAttnResidualMulti + optional RMSNorm (BF16 blocks/partial -> BF16 out).
    pub fn encodeBlockAttnResidualMultiBf16Io(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        blocks_bf16_buf: *const Buffer,
        blocks_bf16_off: u64,
        partial_bf16_buf: ?*const Buffer,
        partial_bf16_off: u64,
        queries_buf: *const Buffer,
        queries_off: u64,
        norm_w_buf: ?*const Buffer,
        norm_w_off: u64,
        out_bf16_buf: *const Buffer,
        out_bf16_off: u64,
        params: BlockAttnResMultiParams,
    ) void {
        const pipe = &(self.block_attn_residual_multi_bf16_io orelse return);
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ params.m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = blocks_bf16_buf, .offset = blocks_bf16_off, .index = 0 },
                .{ .buffer = partial_bf16_buf orelse blocks_bf16_buf, .offset = if (partial_bf16_buf != null) partial_bf16_off else 0, .index = 1 },
                .{ .buffer = queries_buf, .offset = queries_off, .index = 2 },
                .{ .buffer = norm_w_buf orelse queries_buf, .offset = if (norm_w_buf != null) norm_w_off else 0, .index = 3 },
                .{ .buffer = out_bf16_buf, .offset = out_bf16_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(BlockAttnResMultiParams, &params, 5)},
        );
    }

    /// Wave 9 final BlockAttnResidualMulti + RMSNorm (BF16 blocks/partial -> F32 `final_h`).
    pub fn encodeBlockAttnResidualMultiBf16In(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        blocks_bf16_buf: *const Buffer,
        blocks_bf16_off: u64,
        partial_bf16_buf: ?*const Buffer,
        partial_bf16_off: u64,
        queries_buf: *const Buffer,
        queries_off: u64,
        norm_w_buf: ?*const Buffer,
        norm_w_off: u64,
        out_f32_buf: *const Buffer,
        out_f32_off: u64,
        params: BlockAttnResMultiParams,
    ) void {
        const pipe = &(self.block_attn_residual_multi_bf16in orelse return);
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ params.m, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = blocks_bf16_buf, .offset = blocks_bf16_off, .index = 0 },
                .{ .buffer = partial_bf16_buf orelse blocks_bf16_buf, .offset = if (partial_bf16_buf != null) partial_bf16_off else 0, .index = 1 },
                .{ .buffer = queries_buf, .offset = queries_off, .index = 2 },
                .{ .buffer = norm_w_buf orelse queries_buf, .offset = if (norm_w_buf != null) norm_w_off else 0, .index = 3 },
                .{ .buffer = out_f32_buf, .offset = out_f32_off, .index = 4 },
            },
            &.{BytesBinding.fromValue(BlockAttnResMultiParams, &params, 5)},
        );
    }

    pub fn encodeVecAdd(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        a_buf: *const Buffer,
        a_off: u64,
        b_buf: *const Buffer,
        b_off: u64,
        out_buf: *const Buffer,
        out_off: u64,
        count: u32,
    ) MetalError!void {
        const params = ElemParams{ .count = count };
        enc.dispatchThreadsFast(
            &self.vec_add_f32,
            .{ count, 1, 1 },
            .{ @min(@as(u64, 256), count), 1, 1 },
            &.{
                .{ .buffer = a_buf, .offset = a_off, .index = 0 },
                .{ .buffer = b_buf, .offset = b_off, .index = 1 },
                .{ .buffer = out_buf, .offset = out_off, .index = 2 },
            },
            &.{BytesBinding.fromValue(ElemParams, &params, 3)},
        );
    }

    pub fn encodeCopyF32(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        dst_buf: *const Buffer,
        dst_off: u64,
        count: u32,
    ) MetalError!void {
        const params = ElemParams{ .count = count };
        enc.dispatchThreadsFast(
            &self.copy_f32,
            .{ count, 1, 1 },
            .{ @min(@as(u64, 256), count), 1, 1 },
            &.{
                .{ .buffer = src_buf, .offset = src_off, .index = 0 },
                .{ .buffer = dst_buf, .offset = dst_off, .index = 1 },
            },
            &.{BytesBinding.fromValue(ElemParams, &params, 2)},
        );
    }

    pub fn encodeCopyBf16(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        src_buf: *const Buffer,
        src_off: u64,
        dst_buf: *const Buffer,
        dst_off: u64,
        count: u32,
    ) void {
        const pipe = &(self.copy_bf16 orelse return);
        const params = ElemParams{ .count = count };
        enc.dispatchThreadsFast(
            pipe,
            .{ count, 1, 1 },
            .{ @min(@as(u64, 256), count), 1, 1 },
            &.{
                .{ .buffer = src_buf, .offset = src_off, .index = 0 },
                .{ .buffer = dst_buf, .offset = dst_off, .index = 1 },
            },
            &.{BytesBinding.fromValue(ElemParams, &params, 2)},
        );
    }

    pub fn encodeCopyBf16ToF32(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        src_bf16_buf: *const Buffer,
        src_bf16_off: u64,
        dst_f32_buf: *const Buffer,
        dst_f32_off: u64,
        count: u32,
    ) void {
        const pipe = &(self.copy_bf16_to_f32 orelse return);
        const params = ElemParams{ .count = count };
        enc.dispatchThreadsFast(
            pipe,
            .{ count, 1, 1 },
            .{ @min(@as(u64, 256), count), 1, 1 },
            &.{
                .{ .buffer = src_bf16_buf, .offset = src_bf16_off, .index = 0 },
                .{ .buffer = dst_f32_buf, .offset = dst_f32_off, .index = 1 },
            },
            &.{BytesBinding.fromValue(ElemParams, &params, 2)},
        );
    }

    /// Wave 10 in-pass ShortConv prefix checkpoint saver (`[m, channels]` BF16 or F32 ->
    /// `ckpt_pool[ckpt_slots[k] * slot_stride_elems + {0,1,2}*channels + c]`).
    pub fn encodeSconvSaveCkpts(
        self: *const Inkling2KernelLib,
        enc: *ComputeEncoder,
        is_bf16: bool,
        x_buf: *const Buffer,
        x_off: u64,
        prev_state_buf: *const Buffer,
        prev_state_off: u64,
        ckpt_pool_buf: *const Buffer,
        ckpt_pool_off: u64,
        params: SconvCkptParams,
    ) void {
        if (params.num_ckpts == 0) return;
        const pipe = if (is_bf16)
            &(self.sconv_save_ckpts_bf16in orelse return)
        else
            &(self.sconv_save_ckpts_f32in orelse return);
        enc.dispatchThreadgroupsFast(
            pipe,
            .{ (params.channels + 255) / 256, params.num_ckpts, 1 },
            .{ 256, 1, 1 },
            &.{
                .{ .buffer = x_buf, .offset = x_off, .index = 0 },
                .{ .buffer = prev_state_buf, .offset = prev_state_off, .index = 1 },
                .{ .buffer = ckpt_pool_buf, .offset = ckpt_pool_off, .index = 2 },
            },
            &.{BytesBinding.fromValue(SconvCkptParams, &params, 3)},
        );
    }
};

test "metal_kernels: Wave 7/10 param struct sizes match MSL ABI" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(BatchSpecSlotMeta));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(ShortConvBatchedSpecParams));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(KvShortConvBatchedSpecParams));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(Inkling2SdpaBatchedSpecParams));
    try std.testing.expectEqual(@as(usize, 272), @sizeOf(SconvCkptParams));
}

test "metal_kernels: Wave 8/10/11 BF16 activation dispatch guards handle m=0, m=1, and null fallbacks" {
    var klib: Inkling2KernelLib = undefined;
    klib.bf16_gemv_multi_bf16in = null;
    klib.bf16_gemv_fused4_multi_bf16in = null;
    klib.bf16_gemv_smalln_m16_bf16in = null;
    klib.bf16_gemm_64x64_bf16_in = null;
    klib.bf16_gemm_128x128_bf16_in = null;
    klib.bf16_gemm_fused4_128x128_bf16_in = null;
    klib.bf16_gemm_bf16_in = null;
    klib.bf16_gemm_fused4_bf16_in = null;

    try std.testing.expect(!klib.hasBf16LinearForM(0, 2304));
    try std.testing.expect(!klib.hasBf16LinearForM(1, 128));
    try std.testing.expect(!klib.hasBf16LinearForM(1, 2304));
    try std.testing.expect(!klib.hasBf16LinearForM(8, 2304));
    try std.testing.expect(!klib.hasBf16LinearForM(16, 128));
    try std.testing.expect(!klib.hasBf16LinearForM(16, 2304));
    try std.testing.expect(!klib.hasBf16LinearForM(4096, 128));
    try std.testing.expect(!klib.hasBf16LinearFused4ForM(1));
    try std.testing.expect(!klib.hasBf16LinearFused4ForM(8));
    try std.testing.expect(!klib.hasBf16LinearFused4ForM(4096));

    klib.bf16_gemv_multi_bf16_io = null;
    klib.bf16_gemv_fused4_multi_bf16_io = null;
    klib.bf16_gemm_64x64_bf16_io = null;
    klib.bf16_gemm_128x128_bf16_io = null;
    klib.bf16_gemm_fused4_128x128_bf16_io = null;
    klib.bf16_gemm_bf16_io = null;
    klib.bf16_gemm_fused4_bf16_io = null;
    try std.testing.expect(!klib.hasBf16LinearIoForM(0, 2304));
    try std.testing.expect(!klib.hasBf16LinearIoForM(1, 2304));
    try std.testing.expect(!klib.hasBf16LinearIoForM(8, 2304));
    try std.testing.expect(!klib.hasBf16LinearIoForM(16, 2304));
    try std.testing.expect(!klib.hasBf16LinearIoForM(4096, 2304));
    try std.testing.expect(!klib.hasBf16LinearFused4IoForM(0));
    try std.testing.expect(!klib.hasBf16LinearFused4IoForM(1));
    try std.testing.expect(!klib.hasBf16LinearFused4IoForM(8));
    try std.testing.expect(!klib.hasBf16LinearFused4IoForM(16));
    try std.testing.expect(!klib.hasBf16LinearFused4IoForM(4096));
}

test "inkling2: fused HINT8 creative TopK+SumExp and topk_sumexp_rows_f32 match FP64 CPU oracle" {
    const allocator = std.testing.allocator;
    var device = Device.initDefault() catch |err| {
        if (err == MetalError.DeviceUnavailable) return error.SkipZigTest;
        return err;
    };
    defer device.deinit();

    var klib = try Inkling2KernelLib.init(&device);
    defer klib.deinit();
    const hk = &(klib.hint8 orelse return error.SkipZigTest);

    const V: usize = 6003; // non-multiple-of-4 vocab (> K*64 so tile pruning activates cleanly)
    const H: usize = 256;
    const K: usize = 64;
    const inv_temp: f32 = 1.25;
    const softcap: f32 = 30.0;

    // 1. Standalone topk_sumexp_rows_f32 parity: varied rows (even & odd offset), 2003-way tie fallback, and NaN flag.
    {
        const M: usize = 4;
        var logits_buf = try device.allocShared(M * V * 4);
        defer logits_buf.deinit();
        var out_ids_buf = try device.allocShared(M * K * 4);
        defer out_ids_buf.deinit();
        var out_vals_buf = try device.allocShared(M * K * 4);
        defer out_vals_buf.deinit();
        var out_flags_buf = try device.allocShared(M * 4);
        defer out_flags_buf.deinit();
        var out_sum_buf = try device.allocShared(M * 4);
        defer out_sum_buf.deinit();

        const logits = try logits_buf.asSliceMut(f32);
        var state: u64 = 0x9e3779b97f4a7c15;
        for (0..V) |v| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const r0 = @as(f32, @floatFromInt(@as(i32, @intCast((state >> 33) & 0xFFFF)) - 32768)) * 2.5e-4;
            logits[0 * V + v] = r0;
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const r1 = @as(f32, @floatFromInt(@as(i32, @intCast((state >> 33) & 0xFFFF)) - 32768)) * 3.0e-4;
            logits[1 * V + v] = r1;
            logits[2 * V + v] = 1.5; // 2003-way tie forces >1024 radix/tie fallback
            logits[3 * V + v] = r0;
        }
        logits[3 * V + 1001] = std.math.nan(f32);

        var cb = try device.beginCommandBuffer();
        defer cb.deinit();
        var enc = try cb.beginComputeEncoder();
        klib.encodeTopkSumexpRows(
            &enc,
            &logits_buf,
            0,
            &out_ids_buf,
            0,
            &out_vals_buf,
            0,
            &out_flags_buf,
            0,
            &out_sum_buf,
            0,
            @intCast(M),
            @intCast(V),
            @intCast(K),
            inv_temp,
        );
        enc.end();
        _ = try cb.commitAndWait(null, "topk_sumexp_rows_parity");

        const out_ids = try out_ids_buf.asSliceConst(u32);
        const out_vals = try out_vals_buf.asSliceConst(f32);
        const out_flags = try out_flags_buf.asSliceConst(u32);
        const out_sum = try out_sum_buf.asSliceConst(f32);

        try std.testing.expectEqual(@as(u32, 1), out_flags[3]);

        const Pair = struct { val: f32, id: u32 };
        const pairs = try allocator.alloc(Pair, V);
        defer allocator.free(pairs);
        for (0..3) |row| {
            try std.testing.expectEqual(@as(u32, 0), out_flags[row]);
            var max_s: f64 = -std.math.inf(f64);
            for (0..V) |v| {
                const s: f32 = logits[row * V + v];
                pairs[v] = .{ .val = s, .id = @intCast(v) };
                if (@as(f64, s) > max_s) max_s = @as(f64, s);
            }
            var ref_sum: f64 = 0.0;
            for (0..V) |v| ref_sum += @exp((@as(f64, pairs[v].val) - max_s) * @as(f64, inv_temp));
            std.mem.sort(Pair, pairs, {}, struct {
                fn lessThan(_: void, a: Pair, b: Pair) bool {
                    if (a.val != b.val) return a.val > b.val;
                    return a.id < b.id;
                }
            }.lessThan);
            for (0..K) |k_idx| {
                try std.testing.expectEqual(pairs[k_idx].id, out_ids[row * K + k_idx]);
                try std.testing.expectApproxEqAbs(pairs[k_idx].val, out_vals[row * K + k_idx], 1e-4);
            }
            const rel_err = @abs(@as(f64, out_sum[row]) - ref_sum) / @max(ref_sum, 1.0);
            try std.testing.expect(rel_err < 1e-4);
        }
    }

    // 2. Fused HINT8-PC LM Head + Softcap + Tile-Max/SumExp + Stage-2 Bitonic Top-K across m=1, 4, 12.
    {
        var x_buf = try device.allocShared(16 * H * 4);
        defer x_buf.deinit();
        var scratch_act = try device.allocShared(16 * H * 4);
        defer scratch_act.deinit();
        var w_buf = try device.allocShared(V * H);
        defer w_buf.deinit();
        var s_buf = try device.allocShared(V * 4);
        defer s_buf.deinit();

        const x_sl = try x_buf.asSliceMut(f32);
        const w_sl = try w_buf.asSliceMut(i8);
        const s_sl = try s_buf.asSliceMut(f32);
        var rng: u64 = 0x123456789abcdef0;
        for (x_sl) |*xv| {
            rng = rng *% 6364136223846793005 +% 1;
            xv.* = @as(f32, @floatFromInt(@as(i32, @intCast((rng >> 40) & 0xFF)) - 128)) * 0.015;
        }
        for (w_sl) |*wv| {
            rng = rng *% 6364136223846793005 +% 1;
            wv.* = @intCast(@as(i32, @intCast((rng >> 40) & 0x7F)) - 64);
        }
        for (s_sl, 0..) |*sv, idx| sv.* = 0.008 + 0.001 * @as(f32, @floatFromInt(idx % 7));

        const num_tiles_n = (V + 63) / 64;
        var logits_buf = try device.allocShared(16 * V * 4);
        defer logits_buf.deinit();
        var tile_max_buf = try device.allocShared(16 * num_tiles_n * 4);
        defer tile_max_buf.deinit();
        var tile_sum_buf = try device.allocShared(16 * num_tiles_n * 4);
        defer tile_sum_buf.deinit();
        var out_ids_buf = try device.allocShared(16 * K * 4);
        defer out_ids_buf.deinit();
        var out_vals_buf = try device.allocShared(16 * K * 4);
        defer out_vals_buf.deinit();
        var out_flags_buf = try device.allocShared(16 * 4);
        defer out_flags_buf.deinit();
        var out_sum_buf = try device.allocShared(16 * 4);
        defer out_sum_buf.deinit();

        const mat = hint8_mod.Hint8MatrixView{
            .weights = &w_buf,
            .weights_off = 0,
            .scales = &s_buf,
            .scales_off = 0,
            .rows = V,
            .cols = H,
            .seed = hint8_mod.HINT8_SEED,
            .is_per_channel = true,
        };

        const Pair = struct { val: f32, id: u32 };
        const pairs = try allocator.alloc(Pair, V);
        defer allocator.free(pairs);

        for ([_]u32{ 1, 4, 12 }) |m_u32| {
            const m: usize = m_u32;
            var cb = try device.beginCommandBuffer();
            defer cb.deinit();
            var enc = try cb.beginComputeEncoder();
            const ok = hk.encodeHint8LmHeadTopkSumexp(
                &enc,
                &x_buf,
                0,
                &scratch_act,
                0,
                mat,
                &logits_buf,
                0,
                &tile_max_buf,
                0,
                &tile_sum_buf,
                0,
                &out_ids_buf,
                0,
                &out_vals_buf,
                0,
                &out_flags_buf,
                0,
                &out_sum_buf,
                0,
                m_u32,
                @intCast(K),
                inv_temp,
                softcap,
            );
            enc.end();
            _ = try cb.commitAndWait(null, "hint8_fused_topk_sumexp_parity");
            if (m_u32 > 1 and !hk.supports_nax) {
                try std.testing.expect(!ok);
                continue;
            }
            try std.testing.expect(ok);

            const logits = try logits_buf.asSliceConst(f32);
            const out_ids = try out_ids_buf.asSliceConst(u32);
            const out_vals = try out_vals_buf.asSliceConst(f32);
            const out_flags = try out_flags_buf.asSliceConst(u32);
            const out_sum = try out_sum_buf.asSliceConst(f32);

            for (0..m) |row| {
                try std.testing.expectEqual(@as(u32, 0), out_flags[row]);
                var max_s: f64 = -std.math.inf(f64);
                for (0..V) |v| {
                    const s: f32 = logits[row * V + v];
                    pairs[v] = .{ .val = s, .id = @intCast(v) };
                    if (@as(f64, s) > max_s) max_s = @as(f64, s);
                }
                var ref_sum: f64 = 0.0;
                for (0..V) |v| ref_sum += @exp((@as(f64, pairs[v].val) - max_s) * @as(f64, inv_temp));
                std.mem.sort(Pair, pairs, {}, struct {
                    fn lessThan(_: void, a: Pair, b: Pair) bool {
                        if (a.val != b.val) return a.val > b.val;
                        return a.id < b.id;
                    }
                }.lessThan);
                for (0..K) |k_idx| {
                    try std.testing.expectEqual(pairs[k_idx].id, out_ids[row * K + k_idx]);
                    try std.testing.expectApproxEqAbs(pairs[k_idx].val, out_vals[row * K + k_idx], 1e-4);
                }
                const rel_err = @abs(@as(f64, out_sum[row]) - ref_sum) / @max(ref_sum, 1.0);
                try std.testing.expect(rel_err < 1e-4);
            }
        }
    }
}
