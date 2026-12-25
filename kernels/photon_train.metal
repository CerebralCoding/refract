#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define REFRACT_HAS_MPP_NAX 1
#else
#define REFRACT_HAS_MPP_NAX 0
#endif

using namespace metal;

// ---------------------------------------------------------------------------
// Parameter blocks (explicit 4-byte aligned ABI matching src/metal/train_kernels.zig)
// ---------------------------------------------------------------------------

struct TrainMatmulParams {
    uint m;
    uint n;
    uint k;
    uint flags; // bit 0: has_bias (matmul_f32) or accumulate (grad kernels)
};

struct TrainSplitKMatmulParams {
    uint m;
    uint n;
    uint k;
    uint flags;
    uint split_k;
    uint k_chunk;
    uint _pad0;
    uint _pad1;
};

struct TrainSplitKReduceParams {
    uint rows;
    uint cols;
    uint split_k;
    uint flags; // bit 0: has_bias, bit 1: accumulate
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint _pad3;
};

struct BiasGradParams {
    uint m;
    uint n;
    uint accumulate;
    uint _pad;
};

struct TrainRmsNormParams {
    uint rows;
    uint dim;
    float eps;
    uint accumulate;
};

struct TrainElemParams {
    uint count;
    uint flag;
};

struct BatchedRopeParams {
    uint num_seqs;
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint pos_offset;
    float rope_theta;
    float dir; // +1.0f forward, -1.0f backward
    uint _pad;
};

struct BatchedAttnParams {
    uint num_seqs;
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint save_probs; // 1 = write attn_probs [num_seqs, n_heads, tri_len], 0 = skip
    float scale;     // 1.0f / sqrt(head_dim)
    uint _pad;
};

struct CrossEntropyKlParams {
    uint num_seqs;
    uint seq_len;
    uint valid_len;
    uint vocab_size;
    uint top_k;          // 0 = pure CE (for topk kernel); ignored by full_kl kernel
    uint do_backward;    // 1 = write d_logits, 0 = eval only
    float scale_ce;
    float scale_kl;
    float inv_tau;
    uint use_row_weights; // 1 = multiply per-row CE/KL scales by row_weights[global_row]
    uint row_offset;      // starting global row index for chunked vocab CE/KL (0 = full batch)
    uint chunk_rows;      // number of rows in this chunk (0 = num_seqs * seq_len)
};

struct GradNormParams {
    uint count;
    uint _pad;
};

struct AdamWStepParams {
    uint count;
    float lr;
    float beta1;
    float beta2;
    float inv_bc1;
    float inv_bc2;
    float eps;
    float weight_decay; // 0.0f when decay == false
    float clip_scale;
    uint zero_grad; // 1 = zero grad[gid] after update
    uint _pad0;
    uint _pad1;
};

struct HiddenLossParams {
    uint num_seqs;
    uint s_seq_len;
    uint t_seq_len;
    uint valid_len;
    uint start_pos;
    uint t_stride;
    int t_offset;
    uint dim;
    float w_mse;
    float w_cos;
    float grad_scale;
    float eps;
    uint do_backward;
    uint accumulate;
    uint _pad0;
    uint _pad1;
};

struct TopKExtractParams {
    uint num_seqs;
    uint seq_len;
    uint vocab_size;
    uint top_k;
    uint skip_last_pos;
    uint output_probs;
    float inv_tau;
    uint _pad;
};

struct BatchedSwaRopeParams {
    uint num_seqs;
    uint num_chunks;
    uint prefix_len;
    uint chunk_size;
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    float dir; // +1.0f forward, -1.0f backward
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct BatchedSwaAttnParams {
    uint num_seqs;
    uint num_chunks;
    uint prefix_len;
    uint chunk_size;
    uint num_tokens;
    uint swa_window;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint save_probs;
    float scale;
    uint _pad;
};

struct BatchedRecallRopeParams {
    uint num_seqs;
    uint num_blocks;
    uint block_len;
    uint block_stride;
    uint rope_base;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    float dir;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct BatchedSwaRecallAttnParams {
    uint num_seqs;
    uint num_chunks;
    uint prefix_len;
    uint chunk_size;
    uint num_tokens;
    uint swa_window;
    uint meta_stride;
    uint num_metas;
    uint max_k;
    uint max_elig_blocks;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint save_probs;
    float scale;
    uint _pad;
};

struct TeacherBlockAttnParams {
    uint num_seqs;
    uint seq_len;
    uint n_heads;
    uint meta_stride;
    uint num_metas;
    uint accumulate;
    float weight;
    uint _pad;
};

struct GdnConvTrainParams {
    uint num_seqs;
    uint seq_len;
    uint conv_dim;
    uint kernel_size;
    uint accumulate_dx;
    uint accumulate_dw;
    uint _pad0;
    uint _pad1;
};

struct GdnGatePrepParams {
    uint rows;
    uint num_v_heads;
    uint accumulate_dx; // bit 0: accumulate into d_a / d_b
    uint flags;         // bit 0: accumulate dw, bit 1: write d_a_log, bit 2: write d_dt_bias
};

struct GdnRecurrenceParams {
    uint num_seqs;
    uint seq_len;
    uint num_k_heads;
    uint num_v_heads;
    uint key_head_dim;
    uint val_head_dim;
    uint chunk_size;
    uint sub_chunk_size;
    uint save_ckpt;
    float eps;
    float q_scale;
    uint _pad;
};

struct GdnGatedRmsNormParams {
    uint total_heads; // B * T * H_v
    uint head_dim;    // d_v
    float eps;
    uint accumulate;
};

struct SplitQGateTrainParams {
    uint rows;
    uint n_heads;
    uint head_dim;
    uint _pad;
};

struct BatchedPartialRopeParams {
    uint num_seqs;
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float rope_theta;
    float dir; // +1.0f forward, -1.0f backward
};

struct BatchedSwaPartialRopeParams {
    uint num_seqs;
    uint num_chunks;
    uint prefix_len;
    uint chunk_size;
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    float dir; // +1.0f forward, -1.0f backward
    uint _pad0;
    uint _pad1;
};

struct BatchedRecallPartialRopeParams {
    uint num_seqs;
    uint num_blocks;
    uint block_len;
    uint block_stride;
    uint rope_base;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    float dir;
    uint _pad0;
    uint _pad1;
};

// ---------------------------------------------------------------------------
// 1. Forward Tiled SIMD-group GEMM:
//    Y[M, N] = X[M, K] @ W[N, K]^T + optional bias[N]
//    Block tile: 32x32 output, K-tile 32, 4 SIMD-groups (128 threads).
//    Each SIMD-group computes a 16x16 sub-tile via 2x2 simdgroup_float8x8.
//    Handles arbitrary non-divisible M, N, K with zero out-of-bounds access.
// ---------------------------------------------------------------------------

kernel void matmul_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant TrainMatmulParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TILE_STRIDE_B = 36u;
    threadgroup float tile_a[32 * 32];
    threadgroup float tile_b[32 * TILE_STRIDE_B];
    threadgroup float tile_c[32 * 32];

    const uint block_n = tg_id.x * 32u;
    const uint block_m = tg_id.y * 32u;
    if (block_n >= params.n || block_m >= params.m) {
        return;
    }

    const uint sg_m = simd_id >> 1; // 0 or 1
    const uint sg_n = simd_id & 1u; // 0 or 1

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_col = tid & 31u;     // 0..31 along K (128-byte coalesced)
    const uint load_row_base = tid >> 5; // 0..3
    const uint out_col = tid & 31u;
    const uint out_row_base = tid >> 5;

    float sum_r[8];
    float comp_r[8];
    for (uint i = 0u; i < 8u; ++i) {
        sum_r[i] = 0.0f;
        comp_r[i] = 0.0f;
    }

    uint k_iter = 0u;
    for (uint k_base = 0u; k_base < params.k; k_base += 32u, ++k_iter) {
        const uint gk = k_base + load_col;
        const bool k_in_bounds = (gk < params.k);

        // Coalesced load of X tile [32, 32]
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = load_row_base + i * 4u;
            const uint gm = block_m + r;
            tile_a[r * 32u + load_col] =
                (gm < params.m && k_in_bounds) ? x[(size_t)gm * (size_t)params.k + (size_t)gk] : 0.0f;
        }

        // Coalesced load of W tile [32, 32] stored transposed as [32, 32] (padded stride 36)
        for (uint i = 0u; i < 8u; ++i) {
            const uint c = load_row_base + i * 4u;
            const uint gn = block_n + c;
            tile_b[load_col * TILE_STRIDE_B + c] =
                (gn < params.n && k_in_bounds) ? w[(size_t)gn * (size_t)params.k + (size_t)gk] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, tile_a + (sg_m * 16u + 0u) * 32u + kk, 32);
            simdgroup_load(a1, tile_a + (sg_m * 16u + 8u) * 32u + kk, 32);
            simdgroup_load(b0, tile_b + kk * TILE_STRIDE_B + (sg_n * 16u + 0u), TILE_STRIDE_B);
            simdgroup_load(b1, tile_b + kk * TILE_STRIDE_B + (sg_n * 16u + 8u), TILE_STRIDE_B);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Flush partial K-chunk (128 elements) into Neumaier-compensated per-thread accumulators
        // so deep/wide FP32 models (e.g. 36L, d_ff=11008) keep strict <= 1e-4 parity with f64 CPU.
        if ((k_iter & 3u) == 3u || (k_base + 32u >= params.k)) {
            simdgroup_store(acc00, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_store(acc01, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32);
            simdgroup_store(acc10, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_store(acc11, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = 0u; i < 8u; ++i) {
                const uint r = out_row_base + i * 4u;
                const float v = tile_c[r * 32u + out_col];
                const float s = sum_r[i];
                const float t = s + v;
                if (fabs(s) >= fabs(v)) {
                    comp_r[i] += (s - t) + v;
                } else {
                    comp_r[i] += (v - t) + s;
                }
                sum_r[i] = t;
            }

            if (k_base + 32u < params.k) {
                acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const uint gn = block_n + out_col;
    if (gn < params.n) {
        const float b_val = ((params.flags & 1u) != 0u) ? bias[gn] : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = out_row_base + i * 4u;
            const uint gm = block_m + r;
            if (gm < params.m) {
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = (sum_r[i] + comp_r[i]) + b_val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Backward Input Gradient GEMM:
//    dX[M, K] (+)= dY[M, N] @ W[N, K]
//    `flags & 1`: 0 = overwrite dX, 1 = accumulate into dX.
//    Block tile: 32x32 output [M, K], N-tile 32, 4 SIMD-groups (128 threads).
//    Both dY (along N) and W (along K) are loaded 100% coalesced without transpose.
// ---------------------------------------------------------------------------

kernel void matmul_grad_x_f32(
    device const float* dy [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant TrainMatmulParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tile_a[32 * 32];
    threadgroup float tile_b[32 * 32];
    threadgroup float tile_c[32 * 32];

    const uint block_k = tg_id.x * 32u;
    const uint block_m = tg_id.y * 32u;
    if (block_k >= params.k || block_m >= params.m) {
        return;
    }

    const uint sg_m = simd_id >> 1; // 0 or 1
    const uint sg_k = simd_id & 1u; // 0 or 1

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_col = tid & 31u;     // 0..31 (128-byte coalesced)
    const uint load_row_base = tid >> 5; // 0..3

    for (uint n_base = 0u; n_base < params.n; n_base += 32u) {
        const uint gn_a = n_base + load_col;
        const bool n_in_bounds = (gn_a < params.n);

        // Coalesced load of dY tile [32, 32] along N
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = load_row_base + i * 4u;
            const uint gm = block_m + r;
            tile_a[r * 32u + load_col] =
                (gm < params.m && n_in_bounds) ? dy[(size_t)gm * (size_t)params.n + (size_t)gn_a] : 0.0f;
        }

        // Coalesced load of W tile [32, 32] along K
        const uint gk = block_k + load_col;
        const bool k_in_bounds = (gk < params.k);
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = load_row_base + i * 4u;
            const uint gn_b = n_base + r;
            tile_b[r * 32u + load_col] =
                (gn_b < params.n && k_in_bounds) ? w[(size_t)gn_b * (size_t)params.k + (size_t)gk] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint nn = 0u; nn < 32u; nn += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, tile_a + (sg_m * 16u + 0u) * 32u + nn, 32);
            simdgroup_load(a1, tile_a + (sg_m * 16u + 8u) * 32u + nn, 32);
            simdgroup_load(b0, tile_b + nn * 32u + (sg_k * 16u + 0u), 32);
            simdgroup_load(b1, tile_b + nn * 32u + (sg_k * 16u + 8u), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, tile_c + (sg_m * 16u + 0u) * 32u + (sg_k * 16u + 0u), 32);
    simdgroup_store(acc01, tile_c + (sg_m * 16u + 0u) * 32u + (sg_k * 16u + 8u), 32);
    simdgroup_store(acc10, tile_c + (sg_m * 16u + 8u) * 32u + (sg_k * 16u + 0u), 32);
    simdgroup_store(acc11, tile_c + (sg_m * 16u + 8u) * 32u + (sg_k * 16u + 8u), 32);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = tid & 31u;
    const uint out_row_base = tid >> 5;
    const uint gk = block_k + out_col;
    const bool accum = ((params.flags & 1u) != 0u);
    if (gk < params.k) {
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = out_row_base + i * 4u;
            const uint gm = block_m + r;
            if (gm < params.m) {
                const size_t idx = (size_t)gm * (size_t)params.k + (size_t)gk;
                const float val = tile_c[r * 32u + out_col];
                dx[idx] = accum ? (dx[idx] + val) : val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Backward Weight Gradient GEMM:
//    dW[N, K] (+)= dY[M, N]^T @ X[M, K]
//    `flags & 1`: 0 = overwrite dW, 1 = accumulate into dW (default for training).
//    Block tile: 32x32 output [N, K], M-tile 32, 4 SIMD-groups (128 threads).
//    Both dY (along N) and X (along K) are loaded 100% coalesced.
// ---------------------------------------------------------------------------

kernel void matmul_grad_w_f32(
    device const float* dy [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dw [[buffer(2)]],
    constant TrainMatmulParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TILE_STRIDE_A = 36u;
    threadgroup float tile_a[32 * TILE_STRIDE_A];
    threadgroup float tile_b[32 * 32];
    threadgroup float tile_c[32 * 32];

    const uint block_k = tg_id.x * 32u;
    const uint block_n = tg_id.y * 32u;
    if (block_k >= params.k || block_n >= params.n) {
        return;
    }

    const uint sg_n = simd_id >> 1; // 0 or 1
    const uint sg_k = simd_id & 1u; // 0 or 1

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_col = tid & 31u;     // 0..31 (128-byte coalesced)
    const uint load_row_base = tid >> 5; // 0..3

    const uint gn_a = block_n + load_col;
    const bool n_in_bounds = (gn_a < params.n);
    const uint gk_b = block_k + load_col;
    const bool k_in_bounds = (gk_b < params.k);

    for (uint m_base = 0u; m_base < params.m; m_base += 32u) {
        // Coalesced load of dY tile [32, 32] along N, stored transposed as [N_loc=32, M_loc=32]
        for (uint i = 0u; i < 8u; ++i) {
            const uint rm = load_row_base + i * 4u;
            const uint gm = m_base + rm;
            tile_a[load_col * TILE_STRIDE_A + rm] =
                (gm < params.m && n_in_bounds) ? dy[(size_t)gm * (size_t)params.n + (size_t)gn_a] : 0.0f;
        }

        // Coalesced load of X tile [32, 32] along K
        for (uint i = 0u; i < 8u; ++i) {
            const uint rm = load_row_base + i * 4u;
            const uint gm = m_base + rm;
            tile_b[rm * 32u + load_col] =
                (gm < params.m && k_in_bounds) ? x[(size_t)gm * (size_t)params.k + (size_t)gk_b] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint mm = 0u; mm < 32u; mm += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, tile_a + (sg_n * 16u + 0u) * TILE_STRIDE_A + mm, TILE_STRIDE_A);
            simdgroup_load(a1, tile_a + (sg_n * 16u + 8u) * TILE_STRIDE_A + mm, TILE_STRIDE_A);
            simdgroup_load(b0, tile_b + mm * 32u + (sg_k * 16u + 0u), 32);
            simdgroup_load(b1, tile_b + mm * 32u + (sg_k * 16u + 8u), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, tile_c + (sg_n * 16u + 0u) * 32u + (sg_k * 16u + 0u), 32);
    simdgroup_store(acc01, tile_c + (sg_n * 16u + 0u) * 32u + (sg_k * 16u + 8u), 32);
    simdgroup_store(acc10, tile_c + (sg_n * 16u + 8u) * 32u + (sg_k * 16u + 0u), 32);
    simdgroup_store(acc11, tile_c + (sg_n * 16u + 8u) * 32u + (sg_k * 16u + 8u), 32);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = tid & 31u;
    const uint out_row_base = tid >> 5;
    const uint gk = block_k + out_col;
    const bool accum = ((params.flags & 1u) != 0u);
    if (gk < params.k) {
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = out_row_base + i * 4u;
            const uint gn = block_n + r;
            if (gn < params.n) {
                const size_t idx = (size_t)gn * (size_t)params.k + (size_t)gk;
                const float val = tile_c[r * 32u + out_col];
                dw[idx] = accum ? (dw[idx] + val) : val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Backward Bias Gradient Reduction:
//    db[n] (+)= sum_{m=0}^{M-1} dY[m, n]
//    4 SIMD-groups (128 threads) per 32 consecutive output columns (coalesced reads).
// ---------------------------------------------------------------------------

kernel void bias_grad_f32(
    device const float* dy [[buffer(0)]],
    device float* db [[buffer(1)]],
    constant BiasGradParams& params [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[4][32];

    const uint n = tg_id * 32u + simd_lane;
    float acc = 0.0f;
    if (n < params.n) {
        for (uint m = simd_id; m < params.m; m += 4u) {
            acc += dy[(size_t)m * (size_t)params.n + (size_t)n];
        }
    }
    partial[simd_id][simd_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && n < params.n) {
        const float total =
            (partial[0][simd_lane] + partial[1][simd_lane]) +
            (partial[2][simd_lane] + partial[3][simd_lane]);
        db[n] = (params.accumulate != 0u) ? (db[n] + total) : total;
    }
}

// ---------------------------------------------------------------------------
// 5. Training RMSNorm forward saving per-row inv_rms[rows] for exact backward
// ---------------------------------------------------------------------------

kernel void rmsnorm_fwd_train_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    device float* inv_rms_out [[buffer(3)]],
    constant TrainRmsNormParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.rows) {
        return;
    }

    threadgroup float sg_partials[32];
    threadgroup float sg_comp[32];

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* x_row = x + row_off;
    device float* out_row = out + row_off;

    // Neumaier compensated sum-of-squares preserves ~48-bit precision across large D
    // and outlier attention-sink channels (matching CPU f64 RMSNorm).
    float local_sq = 0.0f;
    float local_c = 0.0f;
    for (uint d = tid; d < params.dim; d += tg_size) {
        const float v = x_row[d];
        const float sq = v * v;
        const float sq_err = fma(v, v, -sq);
        const float t = local_sq + sq;
        if (fabs(local_sq) >= fabs(sq)) {
            local_c += ((local_sq - t) + sq) + sq_err;
        } else {
            local_c += ((sq - t) + local_sq) + sq_err;
        }
        local_sq = t;
    }

    const float sg_sum = simd_sum(local_sq);
    const float sg_c = simd_sum(local_c);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
        sg_comp[simd_id] = sg_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float lane_c = (simd_lane < simd_groups) ? sg_comp[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val) + simd_sum(lane_c);
        if (simd_lane == 0u) {
            const float inv_rms = 1.0f / sqrt(total_sq / float(params.dim) + params.eps);
            sg_partials[0] = inv_rms;
            inv_rms_out[tg_id] = inv_rms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint d = tid; d < params.dim; d += tg_size) {
        out_row[d] = x_row[d] * inv_rms * weight[d];
    }
}

// ---------------------------------------------------------------------------
// 6. Training RMSNorm backward dX:
//    dx[r, d] (+)= inv_rms[r] * dy[r, d] * w[d] - coeff * x[r, d]
// ---------------------------------------------------------------------------

kernel void rmsnorm_bwd_dx_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* inv_rms_buf [[buffer(2)]],
    device const float* dy [[buffer(3)]],
    device float* dx [[buffer(4)]],
    constant TrainRmsNormParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.rows) {
        return;
    }

    threadgroup float sg_partials[32];

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* x_row = x + row_off;
    device const float* dy_row = dy + row_off;
    device float* dx_row = dx + row_off;
    const float inv_rms = inv_rms_buf[tg_id];

    float local_dot = 0.0f;
    for (uint d = tid; d < params.dim; d += tg_size) {
        local_dot += (dy_row[d] * weight[d]) * x_row[d];
    }

    float sg_sum = simd_sum(local_dot);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        float dot_ux = simd_sum(lane_val);
        if (simd_lane == 0u) {
            sg_partials[0] = (inv_rms * inv_rms * inv_rms) * dot_ux / float(params.dim);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float coeff = sg_partials[0];
    const bool accum = (params.accumulate != 0u);
    for (uint d = tid; d < params.dim; d += tg_size) {
        const float val = inv_rms * (dy_row[d] * weight[d]) - coeff * x_row[d];
        dx_row[d] = accum ? (dx_row[d] + val) : val;
    }
}

// ---------------------------------------------------------------------------
// 7. Training RMSNorm backward dW:
//    dw[d] (+)= sum_r dy[r, d] * x[r, d] * inv_rms[r]
// ---------------------------------------------------------------------------

kernel void rmsnorm_bwd_dw_f32(
    device const float* x [[buffer(0)]],
    device const float* inv_rms_buf [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dw [[buffer(3)]],
    constant TrainRmsNormParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[4][32];

    const uint d = tg_id * 32u + simd_lane;
    float acc = 0.0f;
    if (d < params.dim) {
        for (uint r = simd_id; r < params.rows; r += 4u) {
            const size_t idx = (size_t)r * (size_t)params.dim + (size_t)d;
            acc += dy[idx] * x[idx] * inv_rms_buf[r];
        }
    }
    partial[simd_id][simd_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && d < params.dim) {
        const float total =
            (partial[0][simd_lane] + partial[1][simd_lane]) +
            (partial[2][simd_lane] + partial[3][simd_lane]);
        dw[d] = (params.accumulate != 0u) ? (dw[d] + total) : total;
    }
}

// ---------------------------------------------------------------------------
// 8. Training SwiGLU backward:
//    d_up[i] = d_fh[i] * silu(gate[i])
//    d_gate[i] = d_fh[i] * up[i] * dsilu(gate[i])
// ---------------------------------------------------------------------------

kernel void silu_mul_bwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device const float* d_fh [[buffer(2)]],
    device float* d_gate [[buffer(3)]],
    device float* d_up [[buffer(4)]],
    constant TrainElemParams& params [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        const float g = gate[gid];
        const float sig = 1.0f / (1.0f + exp(-g));
        const float silu_g = g * sig;
        const float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
        const float dfh = d_fh[gid];
        d_up[gid] = dfh * silu_g;
        d_gate[gid] = dfh * up[gid] * dsilu_dg;
    }
}

// ---------------------------------------------------------------------------
// 9. Batched Half-Split LLaMA RoPE (forward dir=+1.0f, backward dir=-1.0f)
//    Operates in-place on [num_seqs, seq_len, n_heads, head_dim].
// ---------------------------------------------------------------------------

kernel void batched_rope_f32(
    device float* data [[buffer(0)]],
    constant BatchedRopeParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_dim = params.head_dim >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint row_idx = gid.z;
    const uint total_rows = params.num_seqs * params.seq_len;

    if (pair_idx >= half_dim || head_idx >= params.n_heads || row_idx >= total_rows) {
        return;
    }

    const uint s = row_idx % params.seq_len;
    const float pos = float(params.pos_offset + s);
    const float exponent = float(2u * pair_idx) / float(params.head_dim);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle) * params.dir;

    const size_t base = ((size_t)row_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_dim];

    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_dim] = x0 * sin_a + x1 * cos_a;
}

// ---------------------------------------------------------------------------
// 10. Residual add with optional save copy: h[i] += sub[i]; (if flag) saved[i] = h[i]
// ---------------------------------------------------------------------------

kernel void residual_add_save_f32(
    device float* h [[buffer(0)]],
    device const float* sub [[buffer(1)]],
    device float* saved [[buffer(2)]],
    constant TrainElemParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        const float v = h[gid] + sub[gid];
        h[gid] = v;
        if (params.flag != 0u) {
            saved[gid] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Batched Causal GQA Attention Forward (FlashAttention-2 + Fallback)
//     - Fast Path (head_dim <= 64): B_r=32, B_c=32 simdgroup_float8x8 FlashAttention-2
//       Grid: tg_grid = (ceil(seq_len / 32), n_heads, num_seqs), tg = (128, 1, 1) (4 SIMD-groups).
//       Skips strictly-causal future K/V blocks (k_block > q_max), supports GQA & optional save_probs.
//     - Fallback (head_dim > 64): exact 1-query/SIMD-group causal GQA attention
//       Grid: tg_grid = (seq_len, n_heads, num_seqs), tg = (32, 1, 1) (1 SIMD-group).
// ---------------------------------------------------------------------------

inline void load_causal_tile_32x64_f32(
    device const float* src_base,
    size_t tok_stride,
    uint base_tok,
    uint seq_len,
    uint head_dim,
    uint tid,
    threadgroup float* dst_tg,
    uint tg_stride
) {
    const uint load_row_base = tid >> 4;
    const uint load_col4 = (tid & 15u) << 2;
    for (uint i = 0u; i < 4u; ++i) {
        const uint r = load_row_base + i * 8u;
        const uint tok = base_tok + r;
        threadgroup float* dst_row = dst_tg + r * tg_stride + load_col4;
        if (tok < seq_len) {
            device const float* src_row = src_base + (size_t)tok * tok_stride;
            if (load_col4 + 3u < head_dim) {
                const float4 v4 = float4(*(device const packed_float4*)(src_row + load_col4));
                dst_row[0] = v4.x;
                dst_row[1] = v4.y;
                dst_row[2] = v4.z;
                dst_row[3] = v4.w;
            } else {
                for (uint e = 0u; e < 4u; ++e) {
                    const uint d = load_col4 + e;
                    dst_row[e] = (d < head_dim) ? src_row[d] : 0.0f;
                }
            }
        } else {
            dst_row[0] = 0.0f;
            dst_row[1] = 0.0f;
            dst_row[2] = 0.0f;
            dst_row[3] = 0.0f;
        }
    }
}

kernel void batched_causal_attn_fwd_f32(
    device const float* q_rot [[buffer(0)]],
    device const float* k_rot [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device float* ctx_buf [[buffer(3)]],
    device float* attn_probs [[buffer(4)]],
    constant BatchedAttnParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // Shared 13.0 KiB threadgroup scratch pool (+4 padded strides; <=16 KiB => 2 TGs/core!).
    threadgroup float tg_mem[3328];

    const uint head = tg_id.y;
    const uint s_idx = tg_id.z;
    if (head >= params.n_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint seq_len = params.seq_len;
    const uint group_size = n_heads / n_kv_heads;
    const uint kv_h = head / group_size;

    const size_t q_tok_stride = (size_t)n_heads * (size_t)head_dim;
    const size_t kv_tok_stride = (size_t)n_kv_heads * (size_t)head_dim;
    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_len * q_tok_stride;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_len * kv_tok_stride;
    const size_t tri_len = (size_t)seq_len * (size_t)(seq_len + 1u) / 2u;
    const size_t head_prob_base = ((size_t)s_idx * (size_t)n_heads + (size_t)head) * tri_len;

    // -----------------------------------------------------------------------
    // Fast Path: head_dim <= 64 — B_r=32, B_c=32 simdgroup_float8x8 Causal FlashAttention-2
    //            Keeps o_acc[8] + row_max[8] + row_sum[8] in registers; reuses tg_kv for rescale & writeback.
    // -----------------------------------------------------------------------
    if (head_dim <= 64u) {
        const uint q_block = tg_id.x * 32u;
        if (q_block >= seq_len) {
            return;
        }

        constexpr uint KV_STRIDE = 68u;
        constexpr uint S_STRIDE = 36u;
        constexpr float LOG2E = 1.4426950408889634f;
        const float scale_log2e = params.scale * LOG2E;

        threadgroup float* tg_kv = tg_mem;       // [32, 68] = 2176 floats (8.5 KiB)
        threadgroup float* tg_s = tg_mem + 2176; // [32, 36] = 1152 floats (4.5 KiB) -> 13.0 KiB total

        device const float* q_head = q_rot + q_seq_base + (size_t)head * (size_t)head_dim;
        device const float* k_head = k_rot + kv_seq_base + (size_t)kv_h * (size_t)head_dim;
        device const float* v_head = v_buf + kv_seq_base + (size_t)kv_h * (size_t)head_dim;
        device float* out_head = ctx_buf + q_seq_base + (size_t)head * (size_t)head_dim;

        // 1. Load Q[q_block..q_block+32, 0..head_dim] into tg_kv, then into SIMD registers.
        load_causal_tile_32x64_f32(q_head, q_tok_stride, q_block, seq_len, head_dim, tid, tg_kv, KV_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint num_d8 = (head_dim + 7u) >> 3;
        simdgroup_float8x8 q_mat[8];
        simdgroup_float8x8 o_acc[8];
        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_load(q_mat[c], tg_kv + (simd_id * 8u) * KV_STRIDE + c * 8u, KV_STRIDE);
            o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float row_max[8];
        float row_sum[8];
        for (uint i = 0u; i < 8u; ++i) {
            row_max[i] = -FLT_MAX;
            row_sum[i] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float* s_sg_dst = tg_s + (simd_id * 8u) * S_STRIDE;
        threadgroup float* kv_sg_ptr = tg_kv + (simd_id * 8u) * KV_STRIDE;

        // 2. Causal FlashAttention-2 loop: skip strictly future K/V blocks (k_block > q_max).
        const uint q_max = min(q_block + 31u, seq_len - 1u);
        for (uint k_block = 0u; k_block <= q_max; k_block += 32u) {
            // 2a. Cooperative coalesced float4 load of K tile [32, 64].
            load_causal_tile_32x64_f32(k_head, kv_tok_stride, k_block, seq_len, head_dim, tid, tg_kv, KV_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2b. S_sg[8, 32] = Q_sg[8, 64] @ K_tile[32, 64]^T via simdgroup_float8x8.
            simdgroup_float8x8 s_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s_acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s_acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint c = 0u; c < num_d8; ++c) {
                simdgroup_float8x8 k_mat;
                simdgroup_load(k_mat, tg_kv + 0u * KV_STRIDE + c * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc0, q_mat[c], k_mat, s_acc0);
                simdgroup_load(k_mat, tg_kv + 8u * KV_STRIDE + c * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc1, q_mat[c], k_mat, s_acc1);
                simdgroup_load(k_mat, tg_kv + 16u * KV_STRIDE + c * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc2, q_mat[c], k_mat, s_acc2);
                simdgroup_load(k_mat, tg_kv + 24u * KV_STRIDE + c * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc3, q_mat[c], k_mat, s_acc3);
            }

            simdgroup_store(s_acc0, s_sg_dst + 0u, S_STRIDE);
            simdgroup_store(s_acc1, s_sg_dst + 8u, S_STRIDE);
            simdgroup_store(s_acc2, s_sg_dst + 16u, S_STRIDE);
            simdgroup_store(s_acc3, s_sg_dst + 24u, S_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2c. 32-lane hardware causal online softmax on tg_s -> P + lazy register o_acc rescale via tg_kv.
            const uint col = lane;
            const uint k_pos = k_block + col;
            float rescale_row[8];
            bool any_rescale = false;
            for (uint i = 0u; i < 8u; ++i) {
                const uint r = simd_id * 8u + i;
                const uint q_pos = q_block + r;
                const bool causal_valid = (q_pos < seq_len) && (k_pos <= q_pos);
                const float s_val = causal_valid ? (tg_s[r * S_STRIDE + col] * scale_log2e) : -FLT_MAX;

                if (params.save_probs != 0u && q_block > 0u && causal_valid) {
                    const size_t row_tri_off = (size_t)q_pos * (size_t)(q_pos + 1u) / 2u;
                    attn_probs[head_prob_base + row_tri_off + (size_t)k_pos] = s_val;
                }

                const float tile_max = simd_max(s_val);
                const float old_max = row_max[i];
                const float new_max = (k_block == 0u) ? tile_max : max(old_max, tile_max);
                const float p_val = causal_valid ? exp2(s_val - new_max) : 0.0f;
                const float tile_sum = simd_sum(p_val);

                tg_s[r * S_STRIDE + col] = p_val;
                float rescale = 1.0f;
                if (k_block == 0u) {
                    rescale = 0.0f;
                } else if (new_max > old_max) {
                    rescale = exp2(old_max - new_max);
                    any_rescale = true;
                }
                rescale_row[i] = rescale;
                row_max[i] = new_max;
                row_sum[i] = row_sum[i] * rescale + tile_sum;
            }

            if (any_rescale) {
                for (uint c = 0u; c < num_d8; ++c) {
                    simdgroup_store(o_acc[c], kv_sg_ptr + c * 8u, KV_STRIDE);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = 0u; i < 8u; ++i) {
                    const float rs = rescale_row[i];
                    if (rs != 1.0f) {
                        threadgroup float* o_row = kv_sg_ptr + i * KV_STRIDE;
                        if (col < head_dim) o_row[col] *= rs;
                        if (col + 32u < head_dim) o_row[col + 32u] *= rs;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint c = 0u; c < num_d8; ++c) {
                    simdgroup_load(o_acc[c], kv_sg_ptr + c * 8u, KV_STRIDE);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2d. Cooperative coalesced float4 load of V tile [32, 64] into tg_kv.
            load_causal_tile_32x64_f32(v_head, kv_tok_stride, k_block, seq_len, head_dim, tid, tg_kv, KV_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2e. O_sg[8, 64] += P_sg[8, 32] @ V_tile[32, 64] directly in registers!
            simdgroup_float8x8 p0, p1, p2, p3;
            simdgroup_load(p0, s_sg_dst + 0u, S_STRIDE);
            simdgroup_load(p1, s_sg_dst + 8u, S_STRIDE);
            simdgroup_load(p2, s_sg_dst + 16u, S_STRIDE);
            simdgroup_load(p3, s_sg_dst + 24u, S_STRIDE);

            for (uint c = 0u; c < num_d8; ++c) {
                simdgroup_float8x8 v_mat;
                simdgroup_load(v_mat, tg_kv + 0u * KV_STRIDE + c * 8u, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[c], p0, v_mat, o_acc[c]);
                simdgroup_load(v_mat, tg_kv + 8u * KV_STRIDE + c * 8u, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[c], p1, v_mat, o_acc[c]);
                simdgroup_load(v_mat, tg_kv + 16u * KV_STRIDE + c * 8u, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[c], p2, v_mat, o_acc[c]);
                simdgroup_load(v_mat, tg_kv + 24u * KV_STRIDE + c * 8u, KV_STRIDE);
                simdgroup_multiply_accumulate(o_acc[c], p3, v_mat, o_acc[c]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Final row normalization, coalesced writeback via tg_kv, and optional attn_probs materialization.
        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_store(o_acc[c], kv_sg_ptr + c * 8u, KV_STRIDE);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = lane;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = simd_id * 8u + i;
            const uint q_pos = q_block + r;
            if (q_pos < seq_len) {
                const float inv_sum = (row_sum[i] > 0.0f) ? (1.0f / row_sum[i]) : 0.0f;
                device float* dst_row = out_head + (size_t)q_pos * q_tok_stride;
                threadgroup const float* o_row = kv_sg_ptr + i * KV_STRIDE;
                if (col < head_dim) {
                    dst_row[col] = o_row[col] * inv_sum;
                }
                if (col + 32u < head_dim) {
                    dst_row[col + 32u] = o_row[col + 32u] * inv_sum;
                }
                if (params.save_probs != 0u) {
                    const size_t prob_base = head_prob_base + (size_t)q_pos * (size_t)(q_pos + 1u) / 2u;
                    if (q_block == 0u) {
                        if (col <= q_pos) {
                            attn_probs[prob_base + (size_t)col] = tg_s[r * S_STRIDE + col] * inv_sum;
                        }
                    } else {
                        const float final_max = row_max[i];
                        for (uint kp = col; kp <= q_pos; kp += 32u) {
                            attn_probs[prob_base + (size_t)kp] = exp2(attn_probs[prob_base + (size_t)kp] - final_max) * inv_sum;
                        }
                    }
                }
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Fallback Path: head_dim > 64 (1 SIMD group per (q_pos, head, seq))
    // -----------------------------------------------------------------------
    const uint q_pos = tg_id.x;
    if (q_pos >= seq_len) {
        return;
    }

    const size_t q_row_off = q_seq_base + ((size_t)q_pos * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
    device const float* q_vec = q_rot + q_row_off;
    device float* out_vec = ctx_buf + q_row_off;

    const size_t row_tri_off = (size_t)q_pos * (size_t)(q_pos + 1u) / 2u;
    const size_t prob_base = head_prob_base + row_tri_off;

    float q_reg[8];
    float out_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    for (uint r = 0u; r < n_regs; ++r) {
        const uint d = lane + r * 32u;
        q_reg[r] = (d < head_dim) ? q_vec[d] : 0.0f;
        out_reg[r] = 0.0f;
    }

    threadgroup float* scores_tg = tg_mem;
    const bool use_tg_scores = (seq_len <= 512u);

    if (use_tg_scores) {
        float max_score = -INFINITY;
        for (uint k_pos = 0u; k_pos <= q_pos; ++k_pos) {
            device const float* k_vec =
                k_rot + kv_seq_base + ((size_t)k_pos * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            float partial = 0.0f;
            if (n_regs > 0u) {
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = lane + r * 32u;
                    if (d < head_dim) {
                        partial += q_reg[r] * k_vec[d];
                    }
                }
            } else {
                for (uint d = lane; d < head_dim; d += 32u) {
                    partial += q_vec[d] * k_vec[d];
                }
            }
            const float s = simd_sum(partial) * params.scale;
            if (lane == 0u) {
                scores_tg[k_pos] = s;
            }
            if (s > max_score) {
                max_score = s;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float local_sum = 0.0f;
        for (uint k_pos = lane; k_pos <= q_pos; k_pos += 32u) {
            const float e = exp(scores_tg[k_pos] - max_score);
            scores_tg[k_pos] = e;
            local_sum += e;
        }
        const float sum_exp = simd_sum(local_sum);
        const float inv_sum = 1.0f / sum_exp;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (n_regs > 0u) {
            for (uint k_pos = 0u; k_pos <= q_pos; ++k_pos) {
                const float prob = scores_tg[k_pos] * inv_sum;
                if (params.save_probs != 0u && lane == 0u) {
                    attn_probs[prob_base + k_pos] = prob;
                }
                device const float* v_vec =
                    v_buf + kv_seq_base + ((size_t)k_pos * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = lane + r * 32u;
                    if (d < head_dim) {
                        out_reg[r] += prob * v_vec[d];
                    }
                }
            }
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) {
                    out_vec[d] = out_reg[r];
                }
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                out_vec[d] = 0.0f;
            }
            for (uint k_pos = 0u; k_pos <= q_pos; ++k_pos) {
                const float prob = scores_tg[k_pos] * inv_sum;
                if (params.save_probs != 0u && lane == 0u) {
                    attn_probs[prob_base + k_pos] = prob;
                }
                device const float* v_vec =
                    v_buf + kv_seq_base + ((size_t)k_pos * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
                for (uint d = lane; d < head_dim; d += 32u) {
                    out_vec[d] += prob * v_vec[d];
                }
            }
        }
    } else {
        // Fallback for seq_len > 512: exact 2-pass online softmax with zero TG memory limit.
        float m_val = -INFINITY;
        float l_val = 0.0f;
        for (uint k_pos = 0u; k_pos <= q_pos; ++k_pos) {
            device const float* k_vec =
                k_rot + kv_seq_base + ((size_t)k_pos * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            float partial = 0.0f;
            if (n_regs > 0u) {
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = lane + r * 32u;
                    if (d < head_dim) partial += q_reg[r] * k_vec[d];
                }
            } else {
                for (uint d = lane; d < head_dim; d += 32u) {
                    partial += q_vec[d] * k_vec[d];
                }
            }
            const float s = simd_sum(partial) * params.scale;
            const float m_new = max(m_val, s);
            l_val = l_val * exp(m_val - m_new) + exp(s - m_new);
            m_val = m_new;
        }
        const float inv_sum = 1.0f / l_val;

        if (n_regs == 0u) {
            for (uint d = lane; d < head_dim; d += 32u) out_vec[d] = 0.0f;
        }
        for (uint k_pos = 0u; k_pos <= q_pos; ++k_pos) {
            device const float* k_vec =
                k_rot + kv_seq_base + ((size_t)k_pos * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            device const float* v_vec =
                v_buf + kv_seq_base + ((size_t)k_pos * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            float partial = 0.0f;
            if (n_regs > 0u) {
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = lane + r * 32u;
                    if (d < head_dim) partial += q_reg[r] * k_vec[d];
                }
            } else {
                for (uint d = lane; d < head_dim; d += 32u) {
                    partial += q_vec[d] * k_vec[d];
                }
            }
            const float s = simd_sum(partial) * params.scale;
            const float prob = exp(s - m_val) * inv_sum;
            if (params.save_probs != 0u && lane == 0u) {
                attn_probs[prob_base + k_pos] = prob;
            }
            if (n_regs > 0u) {
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = lane + r * 32u;
                    if (d < head_dim) out_reg[r] += prob * v_vec[d];
                }
            } else {
                for (uint d = lane; d < head_dim; d += 32u) {
                    out_vec[d] += prob * v_vec[d];
                }
            }
        }
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) out_vec[d] = out_reg[r];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 11b. Batched Causal GQA Attention Forward for 64 < head_dim <= 128
//      B_r=32, B_c=16 simdgroup_float8x8 Causal FlashAttention-2 (4 SIMD-groups, 128 threads).
//      Fits cleanly in 27.5 KiB threadgroup memory (<= 32 KiB Apple Silicon limit)
//      and eliminates the O(T^2) 2-pass un-tiled fallback for head_dim=128 (SmolLM3-3B).
// ---------------------------------------------------------------------------

inline void load_causal_tile_16x128_f32(
    device const float* src_base,
    size_t tok_stride,
    uint base_tok,
    uint seq_len,
    uint head_dim,
    uint tid,
    threadgroup float* dst_tg,
    uint tg_stride
) {
    const uint load_row_base = tid >> 5;       // 0..3
    const uint load_col4 = (tid & 31u) << 2;   // 0, 4, ..., 124
    for (uint i = 0u; i < 4u; ++i) {
        const uint r = load_row_base + i * 4u; // 0..15
        const uint tok = base_tok + r;
        threadgroup float* dst_row = dst_tg + r * tg_stride + load_col4;
        if (tok < seq_len) {
            device const float* src_row = src_base + (size_t)tok * tok_stride;
            if (load_col4 + 3u < head_dim) {
                const float4 v4 = float4(*(device const packed_float4*)(src_row + load_col4));
                dst_row[0] = v4.x;
                dst_row[1] = v4.y;
                dst_row[2] = v4.z;
                dst_row[3] = v4.w;
            } else {
                for (uint e = 0u; e < 4u; ++e) {
                    const uint d = load_col4 + e;
                    dst_row[e] = (d < head_dim) ? src_row[d] : 0.0f;
                }
            }
        } else {
            dst_row[0] = 0.0f;
            dst_row[1] = 0.0f;
            dst_row[2] = 0.0f;
            dst_row[3] = 0.0f;
        }
    }
}

kernel void batched_causal_attn_fwd_d128_f32(
    device const float* q_rot [[buffer(0)]],
    device const float* k_rot [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device float* ctx_buf [[buffer(3)]],
    device float* attn_probs [[buffer(4)]],
    constant BatchedAttnParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // 10.75 KiB threadgroup scratch (+4 padded strides; <=16 KiB => 2-3 TGs/core!):
    //   tg_kv: [16, 132] = 2112 floats (8.25 KiB)
    //   tg_s:  [32,  20] =  640 floats (2.50 KiB)
    // Keeps o_acc[16], row_max[8], row_sum[8] in registers; reuses tg_kv in two 2-SG halves for rescale & writeback.
    threadgroup float tg_mem[2752];

    const uint head = tg_id.y;
    const uint s_idx = tg_id.z;
    const uint q_block = tg_id.x * 32u;
    if (head >= params.n_heads || s_idx >= params.num_seqs || q_block >= params.seq_len) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint seq_len = params.seq_len;
    const uint group_size = n_heads / n_kv_heads;
    const uint kv_h = head / group_size;

    const size_t q_tok_stride = (size_t)n_heads * (size_t)head_dim;
    const size_t kv_tok_stride = (size_t)n_kv_heads * (size_t)head_dim;
    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_len * q_tok_stride;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_len * kv_tok_stride;
    const size_t tri_len = (size_t)seq_len * (size_t)(seq_len + 1u) / 2u;
    const size_t head_prob_base = ((size_t)s_idx * (size_t)n_heads + (size_t)head) * tri_len;

    constexpr uint KV_STRIDE = 132u;
    constexpr uint S_STRIDE = 20u;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = params.scale * LOG2E;

    threadgroup float* tg_kv = tg_mem;       // [16, 132] = 2112 floats
    threadgroup float* tg_s = tg_mem + 2112; // [32,  20] =  640 floats

    device const float* q_head = q_rot + q_seq_base + (size_t)head * (size_t)head_dim;
    device const float* k_head = k_rot + kv_seq_base + (size_t)kv_h * (size_t)head_dim;
    device const float* v_head = v_buf + kv_seq_base + (size_t)kv_h * (size_t)head_dim;
    device float* out_head = ctx_buf + q_seq_base + (size_t)head * (size_t)head_dim;

    const uint num_d8 = (head_dim + 7u) >> 3;
    simdgroup_float8x8 q_mat[16];
    simdgroup_float8x8 o_acc[16];
    for (uint c = 0u; c < num_d8; ++c) {
        o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float row_max[8];
    float row_sum[8];
    for (uint i = 0u; i < 8u; ++i) {
        row_max[i] = -FLT_MAX;
        row_sum[i] = 0.0f;
    }

    // 1a. Load first 16 Q rows into tg_kv -> SIMD-groups 0 & 1 load into q_mat[0..num_d8].
    load_causal_tile_16x128_f32(q_head, q_tok_stride, q_block, seq_len, head_dim, tid, tg_kv, KV_STRIDE);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id < 2u) {
        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_load(q_mat[c], tg_kv + (simd_id * 8u) * KV_STRIDE + c * 8u, KV_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1b. Load second 16 Q rows into tg_kv -> SIMD-groups 2 & 3 load into q_mat[0..num_d8].
    load_causal_tile_16x128_f32(q_head, q_tok_stride, q_block + 16u, seq_len, head_dim, tid, tg_kv, KV_STRIDE);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id >= 2u) {
        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_load(q_mat[c], tg_kv + ((simd_id - 2u) * 8u) * KV_STRIDE + c * 8u, KV_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Causal FlashAttention-2 loop over 16-token K/V tiles.
    const uint q_max = min(q_block + 31u, seq_len - 1u);
    threadgroup float* s_sg_dst = tg_s + (simd_id * 8u) * S_STRIDE;
    threadgroup float* kv_half_ptr = tg_kv + ((simd_id & 1u) * 8u) * KV_STRIDE;

    for (uint k_block = 0u; k_block <= q_max; k_block += 16u) {
        // 2a. Cooperative coalesced float4 load of K tile [16, 128].
        load_causal_tile_16x128_f32(k_head, kv_tok_stride, k_block, seq_len, head_dim, tid, tg_kv, KV_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. S_sg[8, 16] = Q_sg[8, 128] @ K_tile[16, 128]^T via simdgroup_float8x8.
        simdgroup_float8x8 s_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_float8x8 k_mat;
            simdgroup_load(k_mat, tg_kv + 0u * KV_STRIDE + c * 8u, KV_STRIDE, 0, true);
            simdgroup_multiply_accumulate(s_acc0, q_mat[c], k_mat, s_acc0);
            simdgroup_load(k_mat, tg_kv + 8u * KV_STRIDE + c * 8u, KV_STRIDE, 0, true);
            simdgroup_multiply_accumulate(s_acc1, q_mat[c], k_mat, s_acc1);
        }
        simdgroup_store(s_acc0, s_sg_dst + 0u, S_STRIDE);
        simdgroup_store(s_acc1, s_sg_dst + 8u, S_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Per-SIMD-group online softmax over 16 columns & lazy o_acc rescaling via tg_kv halves.
        const uint col = lane;
        const bool valid_col = (col < 16u);
        const uint k_pos = k_block + col;
        float rescale_row[8];
        bool any_rescale = false;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = simd_id * 8u + i;
            const uint q_pos = q_block + r;
            const bool causal_valid = valid_col && (q_pos < seq_len) && (k_pos <= q_pos);
            const float s_val = causal_valid ? (tg_s[r * S_STRIDE + col] * scale_log2e) : -FLT_MAX;

            if (params.save_probs != 0u && causal_valid) {
                const size_t prob_base = head_prob_base + (size_t)q_pos * (size_t)(q_pos + 1u) / 2u;
                attn_probs[prob_base + (size_t)k_pos] = s_val;
            }

            const float tile_max = simd_max(s_val);
            const float old_max = row_max[i];
            const float new_max = max(old_max, tile_max);
            const float p_val = causal_valid ? exp2(s_val - new_max) : 0.0f;
            const float tile_sum = simd_sum(p_val);

            if (valid_col) {
                tg_s[r * S_STRIDE + col] = p_val;
            }
            float rescale = 1.0f;
            if (k_block == 0u) {
                rescale = 0.0f;
            } else if (new_max > old_max) {
                rescale = exp2(old_max - new_max);
                any_rescale = true;
            }
            rescale_row[i] = rescale;
            row_max[i] = new_max;
            row_sum[i] = row_sum[i] * rescale + tile_sum;
        }

        // Rescale o_acc in two non-overlapping 2-SG passes through tg_kv[16, 132].
        if (simd_id < 2u && any_rescale) {
            for (uint c = 0u; c < num_d8; ++c) {
                simdgroup_store(o_acc[c], kv_half_ptr + c * 8u, KV_STRIDE);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0u; i < 8u; ++i) {
                const float rs = rescale_row[i];
                if (rs != 1.0f) {
                    threadgroup float* o_row = kv_half_ptr + i * KV_STRIDE;
                    if (col < head_dim) o_row[col] *= rs;
                    if (col + 32u < head_dim) o_row[col + 32u] *= rs;
                    if (col + 64u < head_dim) o_row[col + 64u] *= rs;
                    if (col + 96u < head_dim) o_row[col + 96u] *= rs;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0u; c < num_d8; ++c) {
                simdgroup_load(o_acc[c], kv_half_ptr + c * 8u, KV_STRIDE);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id >= 2u && any_rescale) {
            for (uint c = 0u; c < num_d8; ++c) {
                simdgroup_store(o_acc[c], kv_half_ptr + c * 8u, KV_STRIDE);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0u; i < 8u; ++i) {
                const float rs = rescale_row[i];
                if (rs != 1.0f) {
                    threadgroup float* o_row = kv_half_ptr + i * KV_STRIDE;
                    if (col < head_dim) o_row[col] *= rs;
                    if (col + 32u < head_dim) o_row[col + 32u] *= rs;
                    if (col + 64u < head_dim) o_row[col + 64u] *= rs;
                    if (col + 96u < head_dim) o_row[col + 96u] *= rs;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0u; c < num_d8; ++c) {
                simdgroup_load(o_acc[c], kv_half_ptr + c * 8u, KV_STRIDE);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d. Cooperative coalesced float4 load of V tile [16, 128] into tg_kv.
        load_causal_tile_16x128_f32(v_head, kv_tok_stride, k_block, seq_len, head_dim, tid, tg_kv, KV_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e. O_sg[8, 128] += P_sg[8, 16] @ V_tile[16, 128] directly in registers!
        simdgroup_float8x8 p0, p1;
        simdgroup_load(p0, s_sg_dst + 0u, S_STRIDE);
        simdgroup_load(p1, s_sg_dst + 8u, S_STRIDE);

        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_float8x8 v_mat;
            simdgroup_load(v_mat, tg_kv + 0u * KV_STRIDE + c * 8u, KV_STRIDE);
            simdgroup_multiply_accumulate(o_acc[c], p0, v_mat, o_acc[c]);
            simdgroup_load(v_mat, tg_kv + 8u * KV_STRIDE + c * 8u, KV_STRIDE);
            simdgroup_multiply_accumulate(o_acc[c], p1, v_mat, o_acc[c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Final row normalization, coalesced writeback via tg_kv in 2 halves, and optional attn_probs.
    const uint col = lane;
    if (simd_id < 2u) {
        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_store(o_acc[c], kv_half_ptr + c * 8u, KV_STRIDE);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = simd_id * 8u + i;
            const uint q_pos = q_block + r;
            if (q_pos < seq_len) {
                const float inv_sum = (row_sum[i] > 0.0f) ? (1.0f / row_sum[i]) : 0.0f;
                device float* dst_row = out_head + (size_t)q_pos * q_tok_stride;
                threadgroup const float* o_row = kv_half_ptr + i * KV_STRIDE;
                if (col < head_dim) dst_row[col] = o_row[col] * inv_sum;
                if (col + 32u < head_dim) dst_row[col + 32u] = o_row[col + 32u] * inv_sum;
                if (col + 64u < head_dim) dst_row[col + 64u] = o_row[col + 64u] * inv_sum;
                if (col + 96u < head_dim) dst_row[col + 96u] = o_row[col + 96u] * inv_sum;
                if (params.save_probs != 0u) {
                    const size_t prob_base = head_prob_base + (size_t)q_pos * (size_t)(q_pos + 1u) / 2u;
                    const float final_max = row_max[i];
                    for (uint kp = col; kp <= q_pos; kp += 32u) {
                        attn_probs[prob_base + (size_t)kp] = exp2(attn_probs[prob_base + (size_t)kp] - final_max) * inv_sum;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id >= 2u) {
        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_store(o_acc[c], kv_half_ptr + c * 8u, KV_STRIDE);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = simd_id * 8u + i;
            const uint q_pos = q_block + r;
            if (q_pos < seq_len) {
                const float inv_sum = (row_sum[i] > 0.0f) ? (1.0f / row_sum[i]) : 0.0f;
                device float* dst_row = out_head + (size_t)q_pos * q_tok_stride;
                threadgroup const float* o_row = kv_half_ptr + i * KV_STRIDE;
                if (col < head_dim) dst_row[col] = o_row[col] * inv_sum;
                if (col + 32u < head_dim) dst_row[col + 32u] = o_row[col + 32u] * inv_sum;
                if (col + 64u < head_dim) dst_row[col + 64u] = o_row[col + 64u] * inv_sum;
                if (col + 96u < head_dim) dst_row[col + 96u] = o_row[col + 96u] * inv_sum;
                if (params.save_probs != 0u) {
                    const size_t prob_base = head_prob_base + (size_t)q_pos * (size_t)(q_pos + 1u) / 2u;
                    const float final_max = row_max[i];
                    for (uint kp = col; kp <= q_pos; kp += 32u) {
                        attn_probs[prob_base + (size_t)kp] = exp2(attn_probs[prob_base + (size_t)kp] - final_max) * inv_sum;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 12a. Batched Causal GQA Attention Backward (dQ + dot_pd)
//      Grid: tg_grid = (seq_len, n_heads, num_seqs), tg = (32, 1, 1).
//      Computes dot_pd = dot(d_ctx, ctx) = sum_{k<=q} prob[q,k] * dot(d_ctx, v[k]),
//      stores dot_pd_out[(s, q, head)], and writes exact dq[(s, q, head, :)].
// ---------------------------------------------------------------------------

kernel void batched_causal_attn_bwd_dq_f32(
    device const float* k_rot [[buffer(0)]],
    device const float* v_buf [[buffer(1)]],
    device const float* attn_probs [[buffer(2)]],
    device const float* ctx_buf [[buffer(3)]],
    device const float* d_ctx [[buffer(4)]],
    device float* dq [[buffer(5)]],
    device float* dot_pd_out [[buffer(6)]],
    constant BatchedAttnParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint q_pos = tg_id.x;
    const uint head = tg_id.y;
    const uint s_idx = tg_id.z;
    if (q_pos >= params.seq_len || head >= params.n_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint seq_len = params.seq_len;
    const uint group_size = n_heads / n_kv_heads;
    const uint kv_h = head / group_size;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_len * (size_t)n_heads * (size_t)head_dim;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_len * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t q_row_off = q_seq_base + ((size_t)q_pos * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
    device const float* do_vec = d_ctx + q_row_off;
    device const float* ctx_vec = ctx_buf + q_row_off;
    device float* dq_vec = dq + q_row_off;

    const size_t tri_len = (size_t)seq_len * (size_t)(seq_len + 1u) / 2u;
    const size_t row_tri_off = (size_t)q_pos * (size_t)(q_pos + 1u) / 2u;
    const size_t prob_base = ((size_t)s_idx * (size_t)n_heads + (size_t)head) * tri_len + row_tri_off;

    float do_reg[8];
    float dq_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    float dot_pd_partial = 0.0f;
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            const float dv_val = (d < head_dim) ? do_vec[d] : 0.0f;
            do_reg[r] = dv_val;
            dq_reg[r] = 0.0f;
            if (d < head_dim) {
                dot_pd_partial += dv_val * ctx_vec[d];
            }
        }
    } else {
        for (uint d = lane; d < head_dim; d += 32u) {
            dot_pd_partial += do_vec[d] * ctx_vec[d];
            dq_vec[d] = 0.0f;
        }
    }
    const float dot_pd = simd_sum(dot_pd_partial);
    if (lane == 0u) {
        dot_pd_out[((size_t)s_idx * (size_t)seq_len + (size_t)q_pos) * (size_t)n_heads + (size_t)head] = dot_pd;
    }

    for (uint k_pos = 0u; k_pos <= q_pos; ++k_pos) {
        const size_t kv_off = kv_seq_base + ((size_t)k_pos * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
        device const float* k_vec = k_rot + kv_off;
        device const float* v_vec = v_buf + kv_off;
        const float prob = attn_probs[prob_base + k_pos];

        float dp_partial = 0.0f;
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) dp_partial += do_reg[r] * v_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                dp_partial += do_vec[d] * v_vec[d];
            }
        }
        const float dp = simd_sum(dp_partial);
        const float d_score = prob * (dp - dot_pd) * params.scale;

        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) dq_reg[r] += d_score * k_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                dq_vec[d] += d_score * k_vec[d];
            }
        }
    }

    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) dq_vec[d] = dq_reg[r];
        }
    }
}

// ---------------------------------------------------------------------------
// 12b. Batched Causal GQA Attention Backward (dK + dV, zero atomics)
//      Grid: tg_grid = (seq_len, n_kv_heads, num_seqs), tg = (32, 1, 1).
//      Accumulates exact GQA dK and dV across all heads in kv_h's group and
//      all q_pos >= k_pos deterministically with zero atomic contention.
// ---------------------------------------------------------------------------

kernel void batched_causal_attn_bwd_dkv_f32(
    device const float* q_rot [[buffer(0)]],
    device const float* v_buf [[buffer(1)]],
    device const float* attn_probs [[buffer(2)]],
    device const float* d_ctx [[buffer(3)]],
    device const float* dot_pd_buf [[buffer(4)]],
    device float* dk [[buffer(5)]],
    device float* dv [[buffer(6)]],
    constant BatchedAttnParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint k_pos = tg_id.x;
    const uint kv_h = tg_id.y;
    const uint s_idx = tg_id.z;
    if (k_pos >= params.seq_len || kv_h >= params.n_kv_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint seq_len = params.seq_len;
    const uint group_size = n_heads / n_kv_heads;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_len * (size_t)n_heads * (size_t)head_dim;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_len * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t kv_row_off = kv_seq_base + ((size_t)k_pos * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
    device const float* v_vec = v_buf + kv_row_off;
    device float* dk_vec = dk + kv_row_off;
    device float* dv_vec = dv + kv_row_off;

    const size_t tri_len = (size_t)seq_len * (size_t)(seq_len + 1u) / 2u;

    float v_reg[8];
    float dk_reg[8];
    float dv_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            v_reg[r] = (d < head_dim) ? v_vec[d] : 0.0f;
            dk_reg[r] = 0.0f;
            dv_reg[r] = 0.0f;
        }
    } else {
        for (uint d = lane; d < head_dim; d += 32u) {
            dk_vec[d] = 0.0f;
            dv_vec[d] = 0.0f;
        }
    }

    for (uint h_off = 0u; h_off < group_size; ++h_off) {
        const uint head = kv_h * group_size + h_off;
        const size_t head_prob_base = ((size_t)s_idx * (size_t)n_heads + (size_t)head) * tri_len;

        for (uint q_pos = k_pos; q_pos < seq_len; ++q_pos) {
            const size_t q_row_off = q_seq_base + ((size_t)q_pos * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
            device const float* q_vec = q_rot + q_row_off;
            device const float* do_vec = d_ctx + q_row_off;

            const size_t row_tri_off = (size_t)q_pos * (size_t)(q_pos + 1u) / 2u;
            const float prob = attn_probs[head_prob_base + row_tri_off + k_pos];
            const float dot_pd =
                dot_pd_buf[((size_t)s_idx * (size_t)seq_len + (size_t)q_pos) * (size_t)n_heads + (size_t)head];

            float dp_partial = 0.0f;
            if (n_regs > 0u) {
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = lane + r * 32u;
                    if (d < head_dim) {
                        const float do_v = do_vec[d];
                        dp_partial += do_v * v_reg[r];
                        dv_reg[r] += prob * do_v;
                    }
                }
            } else {
                for (uint d = lane; d < head_dim; d += 32u) {
                    const float do_v = do_vec[d];
                    dp_partial += do_v * v_vec[d];
                    dv_vec[d] += prob * do_v;
                }
            }
            const float dp = simd_sum(dp_partial);
            const float d_score = prob * (dp - dot_pd) * params.scale;

            if (n_regs > 0u) {
                for (uint r = 0u; r < n_regs; ++r) {
                    const uint d = lane + r * 32u;
                    if (d < head_dim) {
                        dk_reg[r] += d_score * q_vec[d];
                    }
                }
            } else {
                for (uint d = lane; d < head_dim; d += 32u) {
                    dk_vec[d] += d_score * q_vec[d];
                }
            }
        }
    }

    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) {
                dk_vec[d] = dk_reg[r];
                dv_vec[d] = dv_reg[r];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 13. Fused Softmax + Cross-Entropy + Optional Top-K Teacher KL Distillation
//     Grid: tg_grid = (num_seqs * seq_len, 1, 1), tg = (256, 1, 1).
//     Exact Convention P: position p = 0 (and p >= valid_len) is unsupervised
//     and its d_logits row is zeroed. Uses Kahan summation for FP64-like accuracy
//     over 49,152-vocab softmax denominators.
// ---------------------------------------------------------------------------

kernel void cross_entropy_topk_kl_f32(
    device const float* logits [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device const uint* distill_ids [[buffer(2)]],
    device const float* distill_probs [[buffer(3)]],
    device float* d_logits [[buffer(4)]],
    device float* row_nll_out [[buffer(5)]],
    device float* row_kl_out [[buffer(6)]],
    constant CrossEntropyKlParams& params [[buffer(7)]],
    device const float* row_weights [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint total_rows = params.num_seqs * params.seq_len;
    const uint n_chunk = (params.chunk_rows > 0u) ? params.chunk_rows : total_rows;
    if (tg_id >= n_chunk) {
        return;
    }
    const uint global_row = params.row_offset + tg_id;
    if (global_row >= total_rows) {
        return;
    }

    const uint b = global_row / params.seq_len;
    const uint p = global_row % params.seq_len;
    const size_t row_off = (size_t)tg_id * (size_t)params.vocab_size;

    if (p == 0u || p >= params.valid_len) {
        if (params.do_backward != 0u) {
            device float* d_row = d_logits + row_off;
            for (uint v = tid; v < params.vocab_size; v += tg_size) {
                d_row[v] = 0.0f;
            }
        }
        if (tid == 0u) {
            row_nll_out[global_row] = 0.0f;
            row_kl_out[global_row] = 0.0f;
        }
        return;
    }

    threadgroup float sg_buf1[32];
    threadgroup float sg_buf2[32];

    device const float* row = logits + row_off;
    const bool use_kl = (params.top_k > 0u && params.scale_kl > 0.0f);

    // Pass 1: exact row max
    float local_max = -INFINITY;
    for (uint v = tid; v < params.vocab_size; v += tg_size) {
        const float val = row[v];
        if (val > local_max) local_max = val;
    }
    const float sg_max = simd_max(local_max);
    if (simd_lane == 0u) sg_buf1[simd_id] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v_lane = (simd_lane < simd_groups) ? sg_buf1[simd_lane] : -INFINITY;
        const float tot_max = simd_max(v_lane);
        if (simd_lane == 0u) sg_buf1[0] = tot_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_val = sg_buf1[0];

    // Pass 2: Kahan-summed sum_exp1 (and sum_expt if use_kl)
    float sum1 = 0.0f;
    float comp1 = 0.0f;
    float sumt = 0.0f;
    float compt = 0.0f;
    for (uint v = tid; v < params.vocab_size; v += tg_size) {
        const float diff = row[v] - max_val;
        const float e1 = exp(diff);
        const float y1 = e1 - comp1;
        const float t1 = sum1 + y1;
        comp1 = (t1 - sum1) - y1;
        sum1 = t1;

        if (use_kl) {
            const float et = exp(diff * params.inv_tau);
            const float yt = et - compt;
            const float tt = sumt + yt;
            compt = (tt - sumt) - yt;
            sumt = tt;
        }
    }
    const float sg_s1 = simd_sum(sum1);
    if (simd_lane == 0u) sg_buf1[simd_id] = sg_s1;
    if (use_kl) {
        const float sg_st = simd_sum(sumt);
        if (simd_lane == 0u) sg_buf2[simd_id] = sg_st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float l1 = (simd_lane < simd_groups) ? sg_buf1[simd_lane] : 0.0f;
        const float tot1 = simd_sum(l1);
        if (simd_lane == 0u) sg_buf1[0] = tot1;
        if (use_kl) {
            const float lt = (simd_lane < simd_groups) ? sg_buf2[simd_lane] : 0.0f;
            const float tott = simd_sum(lt);
            if (simd_lane == 0u) sg_buf2[0] = tott;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_sum1 = sg_buf1[0];
    const float inv_sum1 = 1.0f / total_sum1;
    const float total_sumt = use_kl ? sg_buf2[0] : 1.0f;
    const float inv_sumt = use_kl ? (1.0f / total_sumt) : 0.0f;
    const float rw = (params.use_row_weights != 0u) ? row_weights[global_row] : 1.0f;
    const float eff_scale_ce = params.scale_ce * rw;
    const float eff_scale_kl = params.scale_kl * rw;

    // Pass 3: write dense softmax gradient contribution
    if (params.do_backward != 0u) {
        device float* d_row = d_logits + row_off;
        for (uint v = tid; v < params.vocab_size; v += tg_size) {
            const float diff = row[v] - max_val;
            const float p1 = exp(diff) * inv_sum1;
            if (use_kl) {
                const float pt = exp(diff * params.inv_tau) * inv_sumt;
                d_row[v] = p1 * eff_scale_ce + pt * eff_scale_kl;
            } else {
                d_row[v] = p1 * eff_scale_ce;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    // Sparse target & top-K teacher subtractions + exact scalar losses (thread 0, race-free)
    if (tid == 0u) {
        const uint target = tokens[global_row];
        const float lse1 = max_val + log(total_sum1);
        row_nll_out[global_row] = lse1 - row[target];
        if (params.do_backward != 0u) {
            d_logits[row_off + target] -= eff_scale_ce;
        }

        float kl_acc = 0.0f;
        if (use_kl) {
            const float lset = max_val * params.inv_tau + log(total_sumt);
            const size_t k_off = ((size_t)b * (size_t)(params.seq_len - 1u) + (size_t)(p - 1u)) * (size_t)params.top_k;
            for (uint ki = 0u; ki < params.top_k; ++ki) {
                const uint tid_k = distill_ids[k_off + ki];
                const float q = distill_probs[k_off + ki];
                if (params.do_backward != 0u) {
                    d_logits[row_off + tid_k] -= q * eff_scale_kl;
                }
                if (q > 1e-12f) {
                    const float log_p_t = row[tid_k] * params.inv_tau - lset;
                    kl_acc += q * (log(q) - log_p_t);
                }
            }
        }
        row_kl_out[global_row] = max(0.0f, kl_acc);
    }
}

// ---------------------------------------------------------------------------
// 14. Fused Exact Full-Vocab Cross-Entropy + Online Teacher KL Distillation
//     Grid: tg_grid = (num_seqs * seq_len, 1, 1), tg = (256, 1, 1).
//     Aligns student_logits[b, p] with teacher_logits[b, p - 1] (Convention P).
//     Zero top-K truncation error and zero CPU readback of 49,152-vocab logits!
// ---------------------------------------------------------------------------

kernel void cross_entropy_full_kl_f32(
    device const float* student_logits [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device const float* teacher_logits [[buffer(2)]],
    device float* d_logits [[buffer(3)]],
    device float* row_nll_out [[buffer(4)]],
    device float* row_kl_out [[buffer(5)]],
    constant CrossEntropyKlParams& params [[buffer(6)]],
    device const float* row_weights [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint total_rows = params.num_seqs * params.seq_len;
    const uint n_chunk = (params.chunk_rows > 0u) ? params.chunk_rows : total_rows;
    if (tg_id >= n_chunk) {
        return;
    }
    const uint global_row = params.row_offset + tg_id;
    if (global_row >= total_rows) {
        return;
    }

    const uint b = global_row / params.seq_len;
    const uint p = global_row % params.seq_len;
    const size_t s_row_off = (size_t)tg_id * (size_t)params.vocab_size;

    if (p == 0u || p >= params.valid_len) {
        if (params.do_backward != 0u) {
            device float* d_row = d_logits + s_row_off;
            for (uint v = tid; v < params.vocab_size; v += tg_size) {
                d_row[v] = 0.0f;
            }
        }
        if (tid == 0u) {
            row_nll_out[global_row] = 0.0f;
            row_kl_out[global_row] = 0.0f;
        }
        return;
    }

    threadgroup float sg_buf1[32];
    threadgroup float sg_buf2[32];
    threadgroup float sg_buf3[32];

    const size_t t_row_off = ((size_t)b * (size_t)params.seq_len + (size_t)(p - 1u)) * (size_t)params.vocab_size;
    device const float* s_row = student_logits + s_row_off;
    device const float* t_row = teacher_logits + t_row_off;
    const bool use_kl = (params.scale_kl > 0.0f);

    // Pass 1: student max & teacher max
    float s_lmax = -INFINITY;
    float t_lmax = -INFINITY;
    for (uint v = tid; v < params.vocab_size; v += tg_size) {
        const float sv = s_row[v];
        if (sv > s_lmax) s_lmax = sv;
        if (use_kl) {
            const float tv = t_row[v];
            if (tv > t_lmax) t_lmax = tv;
        }
    }
    const float sg_smax = simd_max(s_lmax);
    if (simd_lane == 0u) sg_buf1[simd_id] = sg_smax;
    if (use_kl) {
        const float sg_tmax = simd_max(t_lmax);
        if (simd_lane == 0u) sg_buf2[simd_id] = sg_tmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float sl = (simd_lane < simd_groups) ? sg_buf1[simd_lane] : -INFINITY;
        const float sm = simd_max(sl);
        if (simd_lane == 0u) sg_buf1[0] = sm;
        if (use_kl) {
            const float tl = (simd_lane < simd_groups) ? sg_buf2[simd_lane] : -INFINITY;
            const float tm = simd_max(tl);
            if (simd_lane == 0u) sg_buf2[0] = tm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s_max = sg_buf1[0];
    const float t_max = use_kl ? sg_buf2[0] : 0.0f;

    // Pass 2: Kahan-summed denominators
    float s_sum1 = 0.0f, s_c1 = 0.0f;
    float s_sumt = 0.0f, s_ct = 0.0f;
    float t_sumt = 0.0f, t_ct = 0.0f;
    for (uint v = tid; v < params.vocab_size; v += tg_size) {
        const float sdiff = s_row[v] - s_max;
        const float e1 = exp(sdiff);
        const float y1 = e1 - s_c1;
        const float tmp1 = s_sum1 + y1;
        s_c1 = (tmp1 - s_sum1) - y1;
        s_sum1 = tmp1;

        if (use_kl) {
            const float est = exp(sdiff * params.inv_tau);
            const float ys = est - s_ct;
            const float tmps = s_sumt + ys;
            s_ct = (tmps - s_sumt) - ys;
            s_sumt = tmps;

            const float ett = exp((t_row[v] - t_max) * params.inv_tau);
            const float yt = ett - t_ct;
            const float tmpt = t_sumt + yt;
            t_ct = (tmpt - t_sumt) - yt;
            t_sumt = tmpt;
        }
    }
    const float sg_ss1 = simd_sum(s_sum1);
    if (simd_lane == 0u) sg_buf1[simd_id] = sg_ss1;
    if (use_kl) {
        const float sg_sst = simd_sum(s_sumt);
        const float sg_tst = simd_sum(t_sumt);
        if (simd_lane == 0u) {
            sg_buf2[simd_id] = sg_sst;
            sg_buf3[simd_id] = sg_tst;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float l1 = (simd_lane < simd_groups) ? sg_buf1[simd_lane] : 0.0f;
        const float tot1 = simd_sum(l1);
        if (simd_lane == 0u) sg_buf1[0] = tot1;
        if (use_kl) {
            const float ls = (simd_lane < simd_groups) ? sg_buf2[simd_lane] : 0.0f;
            const float lt = (simd_lane < simd_groups) ? sg_buf3[simd_lane] : 0.0f;
            const float tots = simd_sum(ls);
            const float tott = simd_sum(lt);
            if (simd_lane == 0u) {
                sg_buf2[0] = tots;
                sg_buf3[0] = tott;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_s1 = sg_buf1[0];
    const float inv_s1 = 1.0f / tot_s1;
    const float tot_st = use_kl ? sg_buf2[0] : 1.0f;
    const float tot_tt = use_kl ? sg_buf3[0] : 1.0f;
    const float inv_st = use_kl ? (1.0f / tot_st) : 0.0f;
    const float inv_tt = use_kl ? (1.0f / tot_tt) : 0.0f;
    const float log_st = use_kl ? log(tot_st) : 0.0f;
    const float log_tt = use_kl ? log(tot_tt) : 0.0f;
    const float rw = (params.use_row_weights != 0u) ? row_weights[global_row] : 1.0f;
    const float eff_scale_ce = params.scale_ce * rw;
    const float eff_scale_kl = params.scale_kl * rw;

    // Pass 3: write full-vocab gradient + reduce exact full-vocab KL
    float local_kl = 0.0f;
    float kl_comp = 0.0f;
    device float* d_row = d_logits + s_row_off;
    for (uint v = tid; v < params.vocab_size; v += tg_size) {
        const float sdiff = s_row[v] - s_max;
        if (use_kl) {
            const float tdiff = t_row[v] - t_max;
            const float s_scaled = sdiff * params.inv_tau;
            const float t_scaled = tdiff * params.inv_tau;
            const float p_st = exp(s_scaled) * inv_st;
            const float p_tt = exp(t_scaled) * inv_tt;
            if (params.do_backward != 0u) {
                const float p_s1 = exp(sdiff) * inv_s1;
                d_row[v] = p_s1 * eff_scale_ce + (p_st - p_tt) * eff_scale_kl;
            }
            if (p_tt > 1e-12f) {
                const float term = p_tt * ((t_scaled - log_tt) - (s_scaled - log_st));
                const float yk = term - kl_comp;
                const float tk = local_kl + yk;
                kl_comp = (tk - local_kl) - yk;
                local_kl = tk;
            }
        } else if (params.do_backward != 0u) {
            const float p_s1 = exp(sdiff) * inv_s1;
            d_row[v] = p_s1 * eff_scale_ce;
        }
    }

    if (use_kl) {
        const float sg_kl = simd_sum(local_kl);
        if (simd_lane == 0u) sg_buf1[simd_id] = sg_kl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lk = (simd_lane < simd_groups) ? sg_buf1[simd_lane] : 0.0f;
            const float totk = simd_sum(lk);
            if (simd_lane == 0u) sg_buf1[0] = totk;
        }
    }
    if (params.do_backward != 0u) {
        threadgroup_barrier(mem_flags::mem_device);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const uint target = tokens[global_row];
        row_nll_out[global_row] = (s_max + log(tot_s1)) - s_row[target];
        row_kl_out[global_row] = use_kl ? max(0.0f, sg_buf1[0]) : 0.0f;
        if (params.do_backward != 0u) {
            d_row[target] -= eff_scale_ce;
        }
    }
}

// ---------------------------------------------------------------------------
// 15. GPU Gradient Squared-Norm Partial Reduction
//     Grid: tg_grid = (num_tgs, 1, 1), tg = (256, 1, 1).
//     Each threadgroup grid-strides `grad[0..count)` and writes partial sum_sq.
// ---------------------------------------------------------------------------

kernel void grad_norm_sq_f32(
    device const float* grad [[buffer(0)]],
    device float* partial_sums [[buffer(1)]],
    constant GradNormParams& params [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_buf[32];

    const size_t stride = (size_t)num_tgs * (size_t)tg_size;
    float sum = 0.0f;
    float comp = 0.0f;
    for (size_t i = (size_t)tg_id * (size_t)tg_size + (size_t)tid; i < (size_t)params.count; i += stride) {
        const float g = grad[i];
        const float y = g * g - comp;
        const float t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }

    const float sg_sum = simd_sum(sum);
    if (simd_lane == 0u) sg_buf[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (simd_lane < simd_groups) ? sg_buf[simd_lane] : 0.0f;
        const float tot = simd_sum(v);
        if (simd_lane == 0u) {
            partial_sums[tg_id] = tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 16. GPU Decoupled AdamW Optimizer Step (with optional fused gradient zeroing)
// ---------------------------------------------------------------------------

kernel void adamw_step_f32(
    device float* param [[buffer(0)]],
    device float* grad [[buffer(1)]],
    device float* m_buf [[buffer(2)]],
    device float* v_buf [[buffer(3)]],
    constant AdamWStepParams& params [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        const float g = grad[gid] * params.clip_scale;
        const float m_new = params.beta1 * m_buf[gid] + (1.0f - params.beta1) * g;
        const float v_new = params.beta2 * v_buf[gid] + (1.0f - params.beta2) * g * g;
        m_buf[gid] = m_new;
        v_buf[gid] = v_new;

        const float m_hat = m_new * params.inv_bc1;
        const float v_hat = v_new * params.inv_bc2;
        float w = param[gid];
        if (params.weight_decay > 0.0f) {
            w *= (1.0f - params.lr * params.weight_decay);
        }
        param[gid] = w - params.lr * m_hat / (sqrt(v_hat) + params.eps);
        if (params.zero_grad != 0u) {
            grad[gid] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 17. Fast GPU Zero Fill
// ---------------------------------------------------------------------------

kernel void zero_f32(
    device float* dst [[buffer(0)]],
    constant GradNormParams& params [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        dst[gid] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 17b. Stage-0 Direct Hidden-State Alignment Loss & Exact Analytical dH_s:
//      L(s, t) = w_mse * MSE(s, t) + w_cos * (1 - cos(s, t))
//      Supports Convention P (start_pos=1, t_stride=1, t_offset=-1) and
//      chunk-boundary stack taps (enc1/enc2/dec2). Skips lm_head completely.
//      Grid: tg_grid = (num_seqs * s_seq_len, 1, 1), tg = (min(256, aligned(dim)), 1, 1).
// ---------------------------------------------------------------------------

kernel void hidden_mse_cosine_loss_f32(
    device const float* h_s [[buffer(0)]],
    device const float* h_t [[buffer(1)]],
    device float* d_h_s [[buffer(2)]],
    device float* row_mse_out [[buffer(3)]],
    device float* row_cos_out [[buffer(4)]],
    constant HiddenLossParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint total_rows = params.num_seqs * params.s_seq_len;
    if (tg_id >= total_rows) {
        return;
    }

    const uint b = tg_id / params.s_seq_len;
    const uint p = tg_id % params.s_seq_len;
    const size_t s_row_off = (size_t)tg_id * (size_t)params.dim;
    const int t_pos_signed = static_cast<int>(p * params.t_stride) + params.t_offset;

    const bool supervised =
        (p >= params.start_pos) &&
        (p < params.valid_len) &&
        (t_pos_signed >= 0) &&
        (static_cast<uint>(t_pos_signed) < params.t_seq_len);

    if (!supervised) {
        if (params.do_backward != 0u && params.accumulate == 0u) {
            device float* d_row = d_h_s + s_row_off;
            for (uint d = tid; d < params.dim; d += tg_size) {
                d_row[d] = 0.0f;
            }
        }
        if (tid == 0u) {
            row_mse_out[tg_id] = 0.0f;
            row_cos_out[tg_id] = 0.0f;
        }
        return;
    }

    threadgroup float sg_sq_diff[32];
    threadgroup float sg_dot[32];
    threadgroup float sg_ns[32];
    threadgroup float sg_nt[32];

    const size_t t_row_off = ((size_t)b * (size_t)params.t_seq_len + (size_t)static_cast<uint>(t_pos_signed)) * (size_t)params.dim;
    device const float* s_row = h_s + s_row_off;
    device const float* t_row = h_t + t_row_off;

    float local_sq_diff = 0.0f;
    float local_dot = 0.0f;
    float local_ns = 0.0f;
    float local_nt = 0.0f;

    for (uint d = tid; d < params.dim; d += tg_size) {
        const float sv = s_row[d];
        const float tv = t_row[d];
        const float diff = sv - tv;
        local_sq_diff += diff * diff;
        local_dot += sv * tv;
        local_ns += sv * sv;
        local_nt += tv * tv;
    }

    const float s_sd = simd_sum(local_sq_diff);
    const float s_dt = simd_sum(local_dot);
    const float s_ns = simd_sum(local_ns);
    const float s_nt = simd_sum(local_nt);
    if (simd_lane == 0u) {
        sg_sq_diff[simd_id] = s_sd;
        sg_dot[simd_id] = s_dt;
        sg_ns[simd_id] = s_ns;
        sg_nt[simd_id] = s_nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const bool in_sg = (simd_lane < simd_groups);
        const float tot_sd = simd_sum(in_sg ? sg_sq_diff[simd_lane] : 0.0f);
        const float tot_dt = simd_sum(in_sg ? sg_dot[simd_lane] : 0.0f);
        const float tot_ns = simd_sum(in_sg ? sg_ns[simd_lane] : 0.0f);
        const float tot_nt = simd_sum(in_sg ? sg_nt[simd_lane] : 0.0f);
        if (simd_lane == 0u) {
            sg_sq_diff[0] = tot_sd;
            sg_dot[0] = tot_dt;
            sg_ns[0] = tot_ns;
            sg_nt[0] = tot_nt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_sd = sg_sq_diff[0];
    const float dot = sg_dot[0];
    const float norm_s_sq = sg_ns[0];
    const float norm_t_sq = sg_nt[0];
    const float prod = sqrt(norm_s_sq) * sqrt(norm_t_sq);
    const float inv_dim = 1.0f / float(params.dim);

    if (tid == 0u) {
        row_mse_out[tg_id] = tot_sd * inv_dim;
        const float denom = max(prod, params.eps);
        row_cos_out[tg_id] = 1.0f - (dot / denom);
    }

    if (params.do_backward != 0u) {
        device float* d_row = d_h_s + s_row_off;
        const float mse_coeff = params.grad_scale * params.w_mse * (2.0f * inv_dim);
        const bool small_norm = (prod <= params.eps || norm_s_sq == 0.0f || norm_t_sq == 0.0f);
        const float cos_coeff = small_norm ? (-params.grad_scale * params.w_cos / params.eps) : (-params.grad_scale * params.w_cos / prod);
        const float dot_over_ns = small_norm ? 0.0f : (dot / norm_s_sq);
        const bool accum = (params.accumulate != 0u);

        for (uint d = tid; d < params.dim; d += tg_size) {
            const float sv = s_row[d];
            const float tv = t_row[d];
            float g = mse_coeff * (sv - tv);
            if (params.w_cos != 0.0f) {
                g += small_norm ? (cos_coeff * tv) : (cos_coeff * (tv - dot_over_ns * sv));
            }
            d_row[d] = accum ? (d_row[d] + g) : g;
        }
    }
}

// ---------------------------------------------------------------------------
// 17c. Exact GPU Top-K Extraction (K <= 64) with Zero CPU Readback
//      Buffered 128-element parallel bitonic merge over V=49,152 in 1 DRAM pass.
//      Grid: tg_grid = (out_rows, 1, 1), tg = (256, 1, 1).
//      When skip_last_pos=1, packs teacher rows pos=0..seq_len-2 into [B*(T-1), K]
//      and optionally normalizes top-K softmax probs at 1/tau for cross_entropy_topk_kl_f32.
// ---------------------------------------------------------------------------

inline void bitonic_sort_128_desc(
    threadgroup float* vals,
    threadgroup uint* ids,
    uint tid
) {
    for (uint k_sz = 2u; k_sz <= 128u; k_sz <<= 1u) {
        for (uint j = k_sz >> 1u; j > 0u; j >>= 1u) {
            if (tid < 128u) {
                const uint ixj = tid ^ j;
                if (ixj > tid) {
                    const float va = vals[tid];
                    const float vb = vals[ixj];
                    const uint ia = ids[tid];
                    const uint ib = ids[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    const bool want_desc = ((tid & k_sz) == 0u);
                    if (want_desc ? (!a_better) : a_better) {
                        vals[tid] = vb;
                        vals[ixj] = va;
                        ids[tid] = ib;
                        ids[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void topk_extract_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    constant TopKExtractParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint rows_per_seq = (params.skip_last_pos != 0u) ? (params.seq_len - 1u) : params.seq_len;
    const uint total_out_rows = params.num_seqs * rows_per_seq;
    if (tg_id >= total_out_rows) {
        return;
    }

    const uint b = tg_id / rows_per_seq;
    const uint pos = tg_id % rows_per_seq;
    const size_t src_row_off = ((size_t)b * (size_t)params.seq_len + (size_t)pos) * (size_t)params.vocab_size;
    device const float* row = logits + src_row_off;

    const uint top_k = min(params.top_k, min(64u, params.vocab_size));

    threadgroup float merge_val[128];
    threadgroup uint merge_id[128];
    threadgroup float cand_val[320];
    threadgroup uint cand_id[320];
    threadgroup atomic_uint cand_count;
    threadgroup float sg_sum_buf[4];

    if (tid < 128u) {
        merge_val[tid] = -INFINITY;
        merge_id[tid] = 0u;
    }
    if (tid == 0u) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
    }
    float thresh = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < params.vocab_size; base += 256u) {
        const uint v = base + tid;
        if (v < params.vocab_size) {
            const float val = row[v];
            if (val > thresh || (thresh == -INFINITY)) {
                const uint slot = atomic_fetch_add_explicit(&cand_count, 1u, memory_order_relaxed);
                cand_val[slot] = val;
                cand_id[slot] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cnt = atomic_load_explicit(&cand_count, memory_order_relaxed);
        if (cnt >= 64u) {
            for (uint off = 0u; off < cnt; off += 64u) {
                if (tid < 64u) {
                    const uint idx = off + tid;
                    if (idx < cnt) {
                        merge_val[64u + tid] = cand_val[idx];
                        merge_id[64u + tid] = cand_id[idx];
                    } else {
                        merge_val[64u + tid] = -INFINITY;
                        merge_id[64u + tid] = 0u;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                bitonic_sort_128_desc(merge_val, merge_id, tid);
            }
            if (tid == 0u) {
                atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
            }
            thresh = merge_val[top_k - 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Flush any remaining candidates (< 64)
    const uint rem = atomic_load_explicit(&cand_count, memory_order_relaxed);
    if (rem > 0u) {
        if (tid < 64u) {
            if (tid < rem) {
                merge_val[64u + tid] = cand_val[tid];
                merge_id[64u + tid] = cand_id[tid];
            } else {
                merge_val[64u + tid] = -INFINITY;
                merge_id[64u + tid] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bitonic_sort_128_desc(merge_val, merge_id, tid);
    }

    const size_t dst_off = (size_t)tg_id * (size_t)top_k;
    if (params.output_probs != 0u) {
        const float max_v = merge_val[0];
        float e = 0.0f;
        if (tid < top_k) {
            e = exp((merge_val[tid] - max_v) * params.inv_tau);
        }
        const float sg_s = simd_sum(e);
        if (simd_lane == 0u && simd_id < 2u) {
            sg_sum_buf[simd_id] = sg_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_sum = sg_sum_buf[0] + ((top_k > 32u) ? sg_sum_buf[1] : 0.0f);
        const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        if (tid < top_k) {
            out_ids[dst_off + (size_t)tid] = merge_id[tid];
            out_vals[dst_off + (size_t)tid] = e * inv_sum;
        }
    } else {
        if (tid < top_k) {
            out_ids[dst_off + (size_t)tid] = merge_id[tid];
            out_vals[dst_off + (size_t)tid] = merge_val[tid];
        }
    }
}

// ---------------------------------------------------------------------------
// 18. Apple M5+ BF16 NAX Mixed-Precision Training Kernels
//     Uses MSL 4.0/4.1 <metal_tensor> + mpp::tensor_ops::matmul2d with native
//     bfloat x bfloat -> float accumulation (full 8-bit FP32 exponent -> zero
//     loss scaling needed; master weights/grads/norms/softmax/AdamW stay FP32).
// ---------------------------------------------------------------------------

#if REFRACT_HAS_MPP_NAX

// Pure-ALU 2D L2 cache tile swizzling (8-tile-row strip / 8x8 super-tile bijection).
// Preserves exact 1-to-1 coverage for arbitrary (tiles_x, tiles_y) including partial edge strips.
static inline uint2 swizzle_tile_8x8(uint2 tg_id, uint tiles_x, uint tiles_y) {
    constexpr uint STRIP_H = 8u;
    const uint idx = tg_id.y * tiles_x + tg_id.x;
    const uint strip_tiles = tiles_x * STRIP_H;
    const uint strip_id = idx / strip_tiles;
    const uint tile_y0 = strip_id * STRIP_H;
    const uint actual_h = min(STRIP_H, tiles_y - tile_y0);
    const uint in_strip = idx - strip_id * strip_tiles;
    return uint2(in_strip / actual_h, tile_y0 + (in_strip % actual_h));
}

kernel void cast_f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant GradNormParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const size_t base = (size_t)gid * 4u;
    const size_t n = (size_t)params.count;
    if (base + 3u < n) {
        const float4 v = float4(*(device const packed_float4*)(src + base));
        dst[base + 0u] = bfloat(v.x);
        dst[base + 1u] = bfloat(v.y);
        dst[base + 2u] = bfloat(v.z);
        dst[base + 3u] = bfloat(v.w);
    } else if (base < n) {
        for (size_t i = base; i < n; ++i) {
            dst[i] = bfloat(src[i]);
        }
    }
}

// Forward GEMM (64x128 tile, 4 SIMD-groups, 8x8 L2 tile swizzle):
//   Y[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T + optional bias[N]
kernel void matmul_bf16_nax_f32(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant TrainMatmulParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 128;

    const uint tiles_x = (params.n + 127u) >> 7;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const int block_n = static_cast<int>(tile.x) * TILE_N;
    const int block_m = static_cast<int>(tile.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        static_cast<int>(dynamic_extent),
        false, // transpose_left
        true,  // transpose_right: W is row-major [N, K]
        false, // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w), dextents<int32_t, 2>(K, N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(N, M));

    const bool has_bias = ((params.flags & 1u) != 0u);

    if (block_m + TILE_M <= M && block_n + TILE_N <= N) {
        auto sA = tA.slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.slice<dynamic_extent, TILE_N>(0, block_n);
        auto sC = tC.slice<TILE_N, TILE_M>(block_n, block_m);

        if (!has_bias) {
            op.run(sA, sB, sC);
        } else {
            auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
            op.run(sA, sB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    cT[i] += bias[gn];
                }
            }
            cT.store(sC);
        }
    } else {
        auto mA = tA.slice(0, block_m);
        auto mB = tB.slice(0, block_n);
        auto mC = tC.slice(block_n, block_m);

        if (!has_bias) {
            op.run(mA, mB, mC);
        } else {
            auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            op.run(mA, mB, cT);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < params.n && gm < params.m) {
                        cT[i] += bias[gn];
                    }
                }
            }
            cT.store(mC);
        }
    }
}

// Backward Input Gradient GEMM (64x128 tile, 4 SIMD-groups, 8x8 L2 tile swizzle):
//   dX[M, K] (+)= dY_bf16[M, N] @ W_bf16[N, K]
kernel void matmul_grad_x_bf16_nax_f32(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant TrainMatmulParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_K = 128;

    const uint tiles_x = (params.k + 127u) >> 7;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const int block_k = static_cast<int>(tile.x) * TILE_K;
    const int block_m = static_cast<int>(tile.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_k >= K || block_m >= M) {
        return;
    }

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_K,
        static_cast<int>(dynamic_extent),
        false, // transpose_left: dY is [M, N]
        false, // transpose_right: W is [N, K]
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_K,
        static_cast<int>(dynamic_extent),
        false,
        false,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(dy), dextents<int32_t, 2>(N, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w), dextents<int32_t, 2>(K, N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        dx, dextents<int32_t, 2>(K, M));

    const bool accum = ((params.flags & 1u) != 0u);

    if (block_m + TILE_M <= M && block_k + TILE_K <= K) {
        auto sA = tA.slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.slice<TILE_K, dynamic_extent>(block_k, 0);
        auto sC = tC.slice<TILE_K, TILE_M>(block_k, block_m);

        if (accum) {
            mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroups<4>> op;
            op.run(sA, sB, sC);
        } else {
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroups<4>> op;
            op.run(sA, sB, sC);
        }
    } else {
        auto mA = tA.slice(0, block_m);
        auto mB = tB.slice(block_k, 0);
        auto mC = tC.slice(block_k, block_m);

        if (accum) {
            mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroups<4>> op;
            op.run(mA, mB, mC);
        } else {
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroups<4>> op;
            op.run(mA, mB, mC);
        }
    }
}

// Backward Weight Gradient GEMM (64x128 tile, 4 SIMD-groups, 8x8 L2 tile swizzle):
//   dW[N, K] (+)= dY_bf16[M, N]^T @ X_bf16[M, K]
kernel void matmul_grad_w_bf16_nax_f32(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device float* dw [[buffer(2)]],
    constant TrainMatmulParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 128;

    const uint tiles_x = (params.k + 127u) >> 7;
    const uint tiles_y = (params.n + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const int block_k = static_cast<int>(tile.x) * TILE_K;
    const int block_n = static_cast<int>(tile.y) * TILE_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_k >= K || block_n >= N) {
        return;
    }

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_N,
        TILE_K,
        static_cast<int>(dynamic_extent),
        true,  // transpose_left: dY is [M, N], logical left is [N, M]
        false, // transpose_right: X is [M, K]
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_N,
        TILE_K,
        static_cast<int>(dynamic_extent),
        true,
        false,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(dy), dextents<int32_t, 2>(N, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(K, M));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        dw, dextents<int32_t, 2>(K, N));

    const bool accum = ((params.flags & 1u) != 0u);

    if (block_n + TILE_N <= N && block_k + TILE_K <= K) {
        auto sA = tA.slice<TILE_N, dynamic_extent>(block_n, 0);
        auto sB = tB.slice<TILE_K, dynamic_extent>(block_k, 0);
        auto sC = tC.slice<TILE_K, TILE_N>(block_k, block_n);

        if (accum) {
            mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroups<4>> op;
            op.run(sA, sB, sC);
        } else {
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroups<4>> op;
            op.run(sA, sB, sC);
        }
    } else {
        auto mA = tA.slice(block_n, 0);
        auto mB = tB.slice(block_k, 0);
        auto mC = tC.slice(block_k, block_n);

        if (accum) {
            mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroups<4>> op;
            op.run(mA, mB, mC);
        } else {
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroups<4>> op;
            op.run(mA, mB, mC);
        }
    }
}

// Split-K Forward GEMM along tg_id.z (64x128 tile, 4 SIMD-groups, 8x8 L2 swizzle).
// Writes slice z into partials[z * M * N .. (z + 1) * M * N].
kernel void matmul_bf16_nax_splitk_f32(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant TrainSplitKMatmulParams& params [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 128;

    const uint tiles_x = (params.n + 127u) >> 7;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y || tg_id.z >= params.split_k) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(uint2(tg_id.x, tg_id.y), tiles_x, tiles_y);

    const int block_n = static_cast<int>(tile.x) * TILE_N;
    const int block_m = static_cast<int>(tile.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    device float* slice_out = partials + (size_t)tg_id.z * (size_t)params.m * (size_t)params.n;
    const uint k_start_u = tg_id.z * params.k_chunk;
    if (k_start_u >= params.k) {
        for (uint r = 0u; r < 64u; ++r) {
            const uint gm = static_cast<uint>(block_m) + r;
            const uint gn = static_cast<uint>(block_n) + tid;
            if (gm < params.m && gn < params.n) {
                slice_out[(size_t)gm * (size_t)params.n + (size_t)gn] = 0.0f;
            }
        }
        return;
    }
    const int k_start = static_cast<int>(k_start_u);
    const int k_len = static_cast<int>(min(params.k_chunk, params.k - k_start_u));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x + k_start),
        dextents<int32_t, 2>(k_len, M),
        array<int32_t, 2>{1, K});
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w + k_start),
        dextents<int32_t, 2>(k_len, N),
        array<int32_t, 2>{1, K});
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        slice_out, dextents<int32_t, 2>(N, M));

    if (block_m + TILE_M <= M && block_n + TILE_N <= N) {
        auto sA = tA.slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.slice<dynamic_extent, TILE_N>(0, block_n);
        auto sC = tC.slice<TILE_N, TILE_M>(block_n, block_m);
        op.run(sA, sB, sC);
    } else {
        auto mA = tA.slice(0, block_m);
        auto mB = tB.slice(0, block_n);
        auto mC = tC.slice(block_n, block_m);
        op.run(mA, mB, mC);
    }
}

// Split-K Backward Input Gradient GEMM along tg_id.z (splits reduction dim N).
// Writes slice z into partials[z * M * K .. (z + 1) * M * K].
kernel void matmul_grad_x_bf16_nax_splitk_f32(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant TrainSplitKMatmulParams& params [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_K = 128;

    const uint tiles_x = (params.k + 127u) >> 7;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y || tg_id.z >= params.split_k) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(uint2(tg_id.x, tg_id.y), tiles_x, tiles_y);

    const int block_k = static_cast<int>(tile.x) * TILE_K;
    const int block_m = static_cast<int>(tile.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_k >= K || block_m >= M) {
        return;
    }

    device float* slice_out = partials + (size_t)tg_id.z * (size_t)params.m * (size_t)params.k;
    const uint n_start_u = tg_id.z * params.k_chunk;
    if (n_start_u >= params.n) {
        for (uint r = 0u; r < 64u; ++r) {
            const uint gm = static_cast<uint>(block_m) + r;
            const uint gk = static_cast<uint>(block_k) + tid;
            if (gm < params.m && gk < params.k) {
                slice_out[(size_t)gm * (size_t)params.k + (size_t)gk] = 0.0f;
            }
        }
        return;
    }
    const int n_len = static_cast<int>(min(params.k_chunk, params.n - n_start_u));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_K,
        static_cast<int>(dynamic_extent),
        false,
        false,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(dy + (size_t)n_start_u),
        dextents<int32_t, 2>(n_len, M),
        array<int32_t, 2>{1, N});
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w + (size_t)n_start_u * (size_t)params.k),
        dextents<int32_t, 2>(K, n_len));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        slice_out, dextents<int32_t, 2>(K, M));

    if (block_m + TILE_M <= M && block_k + TILE_K <= K) {
        auto sA = tA.slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.slice<TILE_K, dynamic_extent>(block_k, 0);
        auto sC = tC.slice<TILE_K, TILE_M>(block_k, block_m);
        op.run(sA, sB, sC);
    } else {
        auto mA = tA.slice(0, block_m);
        auto mB = tB.slice(block_k, 0);
        auto mC = tC.slice(block_k, block_m);
        op.run(mA, mB, mC);
    }
}

// Split-K Backward Weight Gradient GEMM along tg_id.z (splits reduction dim M).
// Writes slice z into partials[z * N * K .. (z + 1) * N * K].
kernel void matmul_grad_w_bf16_nax_splitk_f32(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant TrainSplitKMatmulParams& params [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 128;

    const uint tiles_x = (params.k + 127u) >> 7;
    const uint tiles_y = (params.n + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y || tg_id.z >= params.split_k) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(uint2(tg_id.x, tg_id.y), tiles_x, tiles_y);

    const int block_k = static_cast<int>(tile.x) * TILE_K;
    const int block_n = static_cast<int>(tile.y) * TILE_N;
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_k >= K || block_n >= N) {
        return;
    }

    device float* slice_out = partials + (size_t)tg_id.z * (size_t)params.n * (size_t)params.k;
    const uint m_start_u = tg_id.z * params.k_chunk;
    if (m_start_u >= params.m) {
        for (uint r = 0u; r < 64u; ++r) {
            const uint gn = static_cast<uint>(block_n) + r;
            const uint gk = static_cast<uint>(block_k) + tid;
            if (gn < params.n && gk < params.k) {
                slice_out[(size_t)gn * (size_t)params.k + (size_t)gk] = 0.0f;
            }
        }
        return;
    }
    const int m_len = static_cast<int>(min(params.k_chunk, params.m - m_start_u));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_N,
        TILE_K,
        static_cast<int>(dynamic_extent),
        true,
        false,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(dy + (size_t)m_start_u * (size_t)params.n),
        dextents<int32_t, 2>(N, m_len));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x + (size_t)m_start_u * (size_t)params.k),
        dextents<int32_t, 2>(K, m_len));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        slice_out, dextents<int32_t, 2>(K, N));

    if (block_n + TILE_N <= N && block_k + TILE_K <= K) {
        auto sA = tA.slice<TILE_N, dynamic_extent>(block_n, 0);
        auto sB = tB.slice<TILE_K, dynamic_extent>(block_k, 0);
        auto sC = tC.slice<TILE_K, TILE_N>(block_k, block_n);
        op.run(sA, sB, sC);
    } else {
        auto mA = tA.slice(block_n, 0);
        auto mB = tB.slice(block_k, 0);
        auto mC = tC.slice(block_k, block_n);
        op.run(mA, mB, mC);
    }
}

// Deterministic fixed-order Split-K slice reduction (z = 0 .. split_k - 1).
kernel void splitk_reduce_f32(
    device const float* partials [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant TrainSplitKReduceParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= params.cols || row >= params.rows) {
        return;
    }
    const size_t plane = (size_t)params.rows * (size_t)params.cols;
    const size_t idx = (size_t)row * (size_t)params.cols + (size_t)col;
    float sum = 0.0f;
    for (uint z = 0u; z < params.split_k; ++z) {
        sum += partials[(size_t)z * plane + idx];
    }
    if ((params.flags & 1u) != 0u) {
        sum += bias[col];
    }
    if ((params.flags & 2u) != 0u) {
        out[idx] += sum;
    } else {
        out[idx] = sum;
    }
}

#endif // REFRACT_HAS_MPP_NAX

// ---------------------------------------------------------------------------
// 22. Split-Region SWA Batched RoPE (Forward dir=+1, Backward dir=-1) (ADR-0002)
//     Packed rows per seq: `[num_chunks * prefix_len prefix rows | num_tokens token rows]`.
//     - Prefix `(k, r)` uses global RoPE pos `k * chunk_size + r`.
//     - Token `p` uses global RoPE pos `p + prefix_len`.
// ---------------------------------------------------------------------------

kernel void batched_swa_rope_f32(
    device float* data [[buffer(0)]],
    constant BatchedSwaRopeParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_dim = params.head_dim >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint flat_row = gid.z;
    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    const uint total_rows = params.num_seqs * seq_rows;

    if (pair_idx >= half_dim || head_idx >= params.n_heads || flat_row >= total_rows) {
        return;
    }

    const uint row_in_seq = flat_row % seq_rows;
    float pos;
    if (row_in_seq < pref_rows) {
        const uint k = row_in_seq / params.prefix_len;
        const uint r = row_in_seq % params.prefix_len;
        pos = float(k * params.chunk_size + r);
    } else {
        const uint p = row_in_seq - pref_rows;
        pos = float(p + params.prefix_len);
    }

    const float exponent = float(2u * pair_idx) / float(params.head_dim);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle) * params.dir;

    const size_t base = ((size_t)flat_row * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_dim];
    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_dim] = x0 * sin_a + x1 * cos_a;
}

// ---------------------------------------------------------------------------
// 23. Split-Region SWA Attention Forward (ADR-0002)
//     Grid: tg_grid = (seq_rows, n_heads, num_seqs), tg = (32, 1, 1).
//     Saved `attn_probs` layout: `[num_seqs, n_heads, seq_rows, max_keys]`
//     where `max_keys = prefix_len + swa_window + 1`.
// ---------------------------------------------------------------------------

kernel void batched_swa_prefix_attn_fwd_f32(
    device const float* q_rot [[buffer(0)]],
    device const float* k_rot [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device float* ctx_buf [[buffer(3)]],
    device float* attn_probs [[buffer(4)]],
    constant BatchedSwaAttnParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x;
    const uint head = tg_id.y;
    const uint s_idx = tg_id.z;
    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    if (row >= seq_rows || head >= params.n_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint group_size = n_heads / n_kv_heads;
    const uint kv_h = head / group_size;
    const uint max_keys = params.prefix_len + params.swa_window + 1u;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_heads * (size_t)head_dim;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t q_row_off = q_seq_base + ((size_t)row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
    device const float* q_vec = q_rot + q_row_off;
    device float* out_vec = ctx_buf + q_row_off;

    const size_t prob_base =
        (((size_t)s_idx * (size_t)n_heads + (size_t)head) * (size_t)seq_rows + (size_t)row) * (size_t)max_keys;

    const bool is_pref = (row < pref_rows);
    uint k_chunk = 0u;
    uint num_pref_keys = 0u;
    uint tok_q_start = 0u;
    uint num_tok_keys = 0u;
    if (is_pref) {
        k_chunk = row / params.prefix_len;
        const uint r = row % params.prefix_len;
        num_pref_keys = r + 1u;
        num_tok_keys = 0u;
    } else {
        const uint p = row - pref_rows;
        k_chunk = p / params.chunk_size;
        num_pref_keys = params.prefix_len;
        tok_q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
        num_tok_keys = p - tok_q_start + 1u;
    }
    const uint total_keys = num_pref_keys + num_tok_keys;
    const uint pref_key_base = k_chunk * params.prefix_len;

    float q_reg[8];
    float out_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    for (uint r = 0u; r < n_regs; ++r) {
        const uint d = lane + r * 32u;
        q_reg[r] = (d < head_dim) ? q_vec[d] : 0.0f;
        out_reg[r] = 0.0f;
    }

    // Two-pass exact online softmax (no threadgroup memory cap on window W!)
    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint ki = 0u; ki < total_keys; ++ki) {
        const uint k_row = (ki < num_pref_keys)
            ? (pref_key_base + ki)
            : (pref_rows + tok_q_start + (ki - num_pref_keys));
        device const float* k_vec =
            k_rot + kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
        float partial = 0.0f;
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) partial += q_reg[r] * k_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                partial += q_vec[d] * k_vec[d];
            }
        }
        const float s = simd_sum(partial) * params.scale;
        const float m_new = max(m_val, s);
        l_val = l_val * exp(m_val - m_new) + exp(s - m_new);
        m_val = m_new;
    }
    const float inv_sum = 1.0f / l_val;

    if (n_regs == 0u) {
        for (uint d = lane; d < head_dim; d += 32u) out_vec[d] = 0.0f;
    }
    for (uint ki = 0u; ki < total_keys; ++ki) {
        const uint k_row = (ki < num_pref_keys)
            ? (pref_key_base + ki)
            : (pref_rows + tok_q_start + (ki - num_pref_keys));
        const size_t kv_off = kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
        device const float* k_vec = k_rot + kv_off;
        device const float* v_vec = v_buf + kv_off;
        float partial = 0.0f;
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) partial += q_reg[r] * k_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                partial += q_vec[d] * k_vec[d];
            }
        }
        const float s = simd_sum(partial) * params.scale;
        const float prob = exp(s - m_val) * inv_sum;
        if (params.save_probs != 0u && lane == 0u) {
            attn_probs[prob_base + ki] = prob;
        }
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) out_reg[r] += prob * v_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                out_vec[d] += prob * v_vec[d];
            }
        }
    }
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) out_vec[d] = out_reg[r];
        }
    }
}

// ---------------------------------------------------------------------------
// 24a. Split-Region SWA Attention Backward: dQ + dot_pd (ADR-0002)
//      Grid: tg_grid = (seq_rows, n_heads, num_seqs), tg = (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void batched_swa_prefix_attn_bwd_dq_f32(
    device const float* k_rot [[buffer(0)]],
    device const float* v_buf [[buffer(1)]],
    device const float* attn_probs [[buffer(2)]],
    device const float* ctx_buf [[buffer(3)]],
    device const float* d_ctx [[buffer(4)]],
    device float* dq [[buffer(5)]],
    device float* dot_pd_out [[buffer(6)]],
    constant BatchedSwaAttnParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x;
    const uint head = tg_id.y;
    const uint s_idx = tg_id.z;
    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    if (row >= seq_rows || head >= params.n_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint group_size = n_heads / n_kv_heads;
    const uint kv_h = head / group_size;
    const uint max_keys = params.prefix_len + params.swa_window + 1u;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_heads * (size_t)head_dim;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t q_row_off = q_seq_base + ((size_t)row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
    device const float* do_vec = d_ctx + q_row_off;
    device const float* ctx_vec = ctx_buf + q_row_off;
    device float* dq_vec = dq + q_row_off;

    const size_t prob_base =
        (((size_t)s_idx * (size_t)n_heads + (size_t)head) * (size_t)seq_rows + (size_t)row) * (size_t)max_keys;

    float do_reg[8];
    float dq_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    float dot_pd_partial = 0.0f;
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            const float dv_val = (d < head_dim) ? do_vec[d] : 0.0f;
            do_reg[r] = dv_val;
            dq_reg[r] = 0.0f;
            if (d < head_dim) dot_pd_partial += dv_val * ctx_vec[d];
        }
    } else {
        for (uint d = lane; d < head_dim; d += 32u) {
            dot_pd_partial += do_vec[d] * ctx_vec[d];
            dq_vec[d] = 0.0f;
        }
    }
    const float dot_pd = simd_sum(dot_pd_partial);
    if (lane == 0u) {
        dot_pd_out[((size_t)s_idx * (size_t)seq_rows + (size_t)row) * (size_t)n_heads + (size_t)head] = dot_pd;
    }

    const bool is_pref = (row < pref_rows);
    uint k_chunk = 0u;
    uint num_pref_keys = 0u;
    uint tok_q_start = 0u;
    uint num_tok_keys = 0u;
    if (is_pref) {
        k_chunk = row / params.prefix_len;
        const uint r = row % params.prefix_len;
        num_pref_keys = r + 1u;
        num_tok_keys = 0u;
    } else {
        const uint p = row - pref_rows;
        k_chunk = p / params.chunk_size;
        num_pref_keys = params.prefix_len;
        tok_q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
        num_tok_keys = p - tok_q_start + 1u;
    }
    const uint total_keys = num_pref_keys + num_tok_keys;
    const uint pref_key_base = k_chunk * params.prefix_len;

    for (uint ki = 0u; ki < total_keys; ++ki) {
        const uint k_row = (ki < num_pref_keys)
            ? (pref_key_base + ki)
            : (pref_rows + tok_q_start + (ki - num_pref_keys));
        const size_t kv_off = kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
        device const float* k_vec = k_rot + kv_off;
        device const float* v_vec = v_buf + kv_off;
        const float prob = attn_probs[prob_base + ki];

        float dp_partial = 0.0f;
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) dp_partial += do_reg[r] * v_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                dp_partial += do_vec[d] * v_vec[d];
            }
        }
        const float dp = simd_sum(dp_partial);
        const float d_score = prob * (dp - dot_pd) * params.scale;

        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) dq_reg[r] += d_score * k_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                dq_vec[d] += d_score * k_vec[d];
            }
        }
    }

    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) dq_vec[d] = dq_reg[r];
        }
    }
}

// ---------------------------------------------------------------------------
// 24b. Split-Region SWA Attention Backward: dK + dV (Zero Atomics!) (ADR-0002)
//      Grid: tg_grid = (seq_rows, n_kv_heads, num_seqs), tg = (32, 1, 1).
//      Exact reverse-edge traversal:
//        - Prefix key (k, kr): attended by prefix queries qr in [kr..R_1-1] of chunk k
//          AND token queries p in [k*C_1 .. min(num_tokens, (k+1)*C_1) - 1].
//        - Token key q_pos: attended by token queries p in [q_pos .. min(num_tokens-1, q_pos+W)].
// ---------------------------------------------------------------------------

kernel void batched_swa_prefix_attn_bwd_dkv_f32(
    device const float* q_rot [[buffer(0)]],
    device const float* v_buf [[buffer(1)]],
    device const float* attn_probs [[buffer(2)]],
    device const float* d_ctx [[buffer(3)]],
    device const float* dot_pd_buf [[buffer(4)]],
    device float* dk [[buffer(5)]],
    device float* dv [[buffer(6)]],
    constant BatchedSwaAttnParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint k_row = tg_id.x;
    const uint kv_h = tg_id.y;
    const uint s_idx = tg_id.z;
    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    if (k_row >= seq_rows || kv_h >= params.n_kv_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint group_size = n_heads / n_kv_heads;
    const uint max_keys = params.prefix_len + params.swa_window + 1u;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_heads * (size_t)head_dim;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t kv_row_off = kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
    device const float* v_vec = v_buf + kv_row_off;
    device float* dk_vec = dk + kv_row_off;
    device float* dv_vec = dv + kv_row_off;

    float v_reg[8];
    float dk_reg[8];
    float dv_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            v_reg[r] = (d < head_dim) ? v_vec[d] : 0.0f;
            dk_reg[r] = 0.0f;
            dv_reg[r] = 0.0f;
        }
    } else {
        for (uint d = lane; d < head_dim; d += 32u) {
            dk_vec[d] = 0.0f;
            dv_vec[d] = 0.0f;
        }
    }

    const bool is_pref_key = (k_row < pref_rows);

    for (uint h_off = 0u; h_off < group_size; ++h_off) {
        const uint head = kv_h * group_size + h_off;
        const size_t head_prob_base =
            ((size_t)s_idx * (size_t)n_heads + (size_t)head) * (size_t)seq_rows * (size_t)max_keys;

        if (is_pref_key) {
            const uint k_chunk = k_row / params.prefix_len;
            const uint kr = k_row % params.prefix_len;

            // (a) Prefix queries in chunk k: qr in kr .. prefix_len - 1
            for (uint qr = kr; qr < params.prefix_len; ++qr) {
                const uint q_row = k_chunk * params.prefix_len + qr;
                const size_t q_row_off = q_seq_base + ((size_t)q_row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
                device const float* q_vec = q_rot + q_row_off;
                device const float* do_vec = d_ctx + q_row_off;
                const float prob = attn_probs[head_prob_base + (size_t)q_row * (size_t)max_keys + (size_t)kr];
                const float dot_pd = dot_pd_buf[((size_t)s_idx * (size_t)seq_rows + (size_t)q_row) * (size_t)n_heads + (size_t)head];

                float dp_partial = 0.0f;
                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) dp_partial += do_vec[d] * v_reg[r];
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) dp_partial += do_vec[d] * v_vec[d];
                }
                const float d_score = prob * (simd_sum(dp_partial) - dot_pd) * params.scale;

                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) {
                            dv_reg[r] += prob * do_vec[d];
                            dk_reg[r] += d_score * q_vec[d];
                        }
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) {
                        dv_vec[d] += prob * do_vec[d];
                        dk_vec[d] += d_score * q_vec[d];
                    }
                }
            }

            // (b) Token queries belonging to chunk k: p in [k_chunk * C_1, min(num_tokens, (k_chunk + 1) * C_1))
            const uint p_start = k_chunk * params.chunk_size;
            const uint p_end = min(params.num_tokens, (k_chunk + 1u) * params.chunk_size);
            for (uint p = p_start; p < p_end; ++p) {
                const uint q_row = pref_rows + p;
                const size_t q_row_off = q_seq_base + ((size_t)q_row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
                device const float* q_vec = q_rot + q_row_off;
                device const float* do_vec = d_ctx + q_row_off;
                const float prob = attn_probs[head_prob_base + (size_t)q_row * (size_t)max_keys + (size_t)kr];
                const float dot_pd = dot_pd_buf[((size_t)s_idx * (size_t)seq_rows + (size_t)q_row) * (size_t)n_heads + (size_t)head];

                float dp_partial = 0.0f;
                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) dp_partial += do_vec[d] * v_reg[r];
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) dp_partial += do_vec[d] * v_vec[d];
                }
                const float d_score = prob * (simd_sum(dp_partial) - dot_pd) * params.scale;

                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) {
                            dv_reg[r] += prob * do_vec[d];
                            dk_reg[r] += d_score * q_vec[d];
                        }
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) {
                        dv_vec[d] += prob * do_vec[d];
                        dk_vec[d] += d_score * q_vec[d];
                    }
                }
            }
        } else {
            // Token key q_pos: attended by token queries p in [q_pos, min(num_tokens - 1, q_pos + W)]
            const uint q_pos = k_row - pref_rows;
            const uint p_end_excl = min(params.num_tokens, q_pos + params.swa_window + 1u);
            for (uint p = q_pos; p < p_end_excl; ++p) {
                const uint q_row = pref_rows + p;
                const uint p_q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
                const uint prob_ki = params.prefix_len + (q_pos - p_q_start);
                const size_t q_row_off = q_seq_base + ((size_t)q_row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
                device const float* q_vec = q_rot + q_row_off;
                device const float* do_vec = d_ctx + q_row_off;
                const float prob = attn_probs[head_prob_base + (size_t)q_row * (size_t)max_keys + (size_t)prob_ki];
                const float dot_pd = dot_pd_buf[((size_t)s_idx * (size_t)seq_rows + (size_t)q_row) * (size_t)n_heads + (size_t)head];

                float dp_partial = 0.0f;
                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) dp_partial += do_vec[d] * v_reg[r];
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) dp_partial += do_vec[d] * v_vec[d];
                }
                const float d_score = prob * (simd_sum(dp_partial) - dot_pd) * params.scale;

                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) {
                            dv_reg[r] += prob * do_vec[d];
                            dk_reg[r] += d_score * q_vec[d];
                        }
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) {
                        dv_vec[d] += prob * do_vec[d];
                        dk_vec[d] += d_score * q_vec[d];
                    }
                }
            }
        }
    }

    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) {
                dk_vec[d] = dk_reg[r];
                dv_vec[d] = dv_reg[r];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 20. Batched Recall-Block RoPE Forward & Backward (ADR-0007)
//     Grid: (half_dim, n_heads, num_seqs * num_blocks * block_len)
//     Block `m` (`0..num_blocks-1`) token `b` (`0..block_len-1`) uses exact global
//     RoPE position `m * block_len + b + rope_base` (`dir = +1.0f` fwd, `-1.0f` bwd).
// ---------------------------------------------------------------------------

kernel void batched_recall_block_rope_f32(
    device float* data [[buffer(0)]],
    constant BatchedRecallRopeParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_dim = params.head_dim >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint flat_row = gid.z;
    const uint total_rows = params.num_seqs * params.num_blocks * params.block_len;
    if (pair_idx >= half_dim || head_idx >= params.n_heads || flat_row >= total_rows) {
        return;
    }

    const uint blk_rows = params.num_blocks * params.block_len;
    const uint row_in_seq = flat_row % blk_rows;
    const uint m = row_in_seq / params.block_len;
    const uint b = row_in_seq % params.block_len;
    const float pos = float(m * params.block_stride + b + params.rope_base);

    const float exponent = float(2u * pair_idx) / float(params.head_dim);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle) * params.dir;

    const size_t base = ((size_t)flat_row * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_dim];
    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_dim] = x0 * sin_a + x1 * cos_a;
}

// ---------------------------------------------------------------------------
// 27. 3-Region Split-Attention SWA + Sparse Fine-Block Recall Forward (ADR-0006)
//     Grid: tg_grid = (seq_rows, n_heads, num_seqs), tg = (32, 1, 1).
//     Saved `attn_probs` layout: `[num_seqs, n_heads, seq_rows, max_keys]`
//     where `max_keys = prefix_len + max_k * meta_stride + swa_window + 1`.
// ---------------------------------------------------------------------------

kernel void batched_swa_recall_attn_fwd_f32(
    device const float* q_rot [[buffer(0)]],
    device const float* k_rot [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device const float* recall_k [[buffer(3)]],
    device const float* recall_v [[buffer(4)]],
    device const uint* meta_sel_counts [[buffer(5)]],
    device const uint* meta_sel_blocks [[buffer(6)]],
    device float* ctx_buf [[buffer(7)]],
    device float* attn_probs [[buffer(8)]],
    constant BatchedSwaRecallAttnParams& params [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x;
    const uint head = tg_id.y;
    const uint s_idx = tg_id.z;
    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    if (row >= seq_rows || head >= params.n_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint group_size = n_heads / n_kv_heads;
    const uint kv_h = head / group_size;
    const uint max_keys = params.prefix_len + params.max_k * params.meta_stride + params.swa_window + 1u;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_heads * (size_t)head_dim;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t recall_seq_rows = (size_t)params.max_elig_blocks * (size_t)params.meta_stride;
    const size_t recall_seq_base = (size_t)s_idx * recall_seq_rows * (size_t)n_kv_heads * (size_t)head_dim;

    const size_t q_row_off = q_seq_base + ((size_t)row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
    device const float* q_vec = q_rot + q_row_off;
    device float* out_vec = ctx_buf + q_row_off;

    const size_t prob_base =
        (((size_t)s_idx * (size_t)n_heads + (size_t)head) * (size_t)seq_rows + (size_t)row) * (size_t)max_keys;

    const bool is_pref = (row < pref_rows);
    uint k_chunk = 0u;
    uint num_pref_keys = 0u;
    uint g_meta = 0u;
    uint num_recall_keys = 0u;
    uint tok_q_start = 0u;
    uint num_tok_keys = 0u;
    if (is_pref) {
        k_chunk = row / params.prefix_len;
        const uint r = row % params.prefix_len;
        num_pref_keys = r + 1u;
    } else {
        const uint p = row - pref_rows;
        k_chunk = p / params.chunk_size;
        num_pref_keys = params.prefix_len;
        g_meta = p / params.meta_stride;
        const uint sel_k = meta_sel_counts[(size_t)s_idx * (size_t)params.num_metas + (size_t)g_meta];
        num_recall_keys = sel_k * params.meta_stride;
        tok_q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
        num_tok_keys = p - tok_q_start + 1u;
    }
    const uint pref_plus_recall = num_pref_keys + num_recall_keys;
    const uint total_keys = pref_plus_recall + num_tok_keys;
    const uint pref_key_base = k_chunk * params.prefix_len;
    const size_t meta_blk_base = ((size_t)s_idx * (size_t)params.num_metas + (size_t)g_meta) * (size_t)params.max_k;

    float q_reg[8];
    float out_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    for (uint r = 0u; r < n_regs; ++r) {
        const uint d = lane + r * 32u;
        q_reg[r] = (d < head_dim) ? q_vec[d] : 0.0f;
        out_reg[r] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint ki = 0u; ki < total_keys; ++ki) {
        device const float* k_vec;
        if (ki < num_pref_keys) {
            const uint k_row = pref_key_base + ki;
            k_vec = k_rot + kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
        } else if (ki < pref_plus_recall) {
            const uint ri = ki - num_pref_keys;
            const uint bi = ri / params.meta_stride;
            const uint b = ri % params.meta_stride;
            const uint m = meta_sel_blocks[meta_blk_base + (size_t)bi];
            const size_t r_row = (size_t)m * (size_t)params.meta_stride + (size_t)b;
            k_vec = recall_k + recall_seq_base + (r_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
        } else {
            const uint k_row = pref_rows + tok_q_start + (ki - pref_plus_recall);
            k_vec = k_rot + kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
        }
        float partial = 0.0f;
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) partial += q_reg[r] * k_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                partial += q_vec[d] * k_vec[d];
            }
        }
        const float s = simd_sum(partial) * params.scale;
        const float m_new = max(m_val, s);
        l_val = l_val * exp(m_val - m_new) + exp(s - m_new);
        m_val = m_new;
    }
    const float inv_sum = 1.0f / l_val;

    if (n_regs == 0u) {
        for (uint d = lane; d < head_dim; d += 32u) out_vec[d] = 0.0f;
    }
    for (uint ki = 0u; ki < total_keys; ++ki) {
        device const float* k_vec;
        device const float* v_vec;
        if (ki < num_pref_keys) {
            const uint k_row = pref_key_base + ki;
            const size_t kv_off = kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            k_vec = k_rot + kv_off;
            v_vec = v_buf + kv_off;
        } else if (ki < pref_plus_recall) {
            const uint ri = ki - num_pref_keys;
            const uint bi = ri / params.meta_stride;
            const uint b = ri % params.meta_stride;
            const uint m = meta_sel_blocks[meta_blk_base + (size_t)bi];
            const size_t r_row = (size_t)m * (size_t)params.meta_stride + (size_t)b;
            const size_t kv_off = recall_seq_base + (r_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            k_vec = recall_k + kv_off;
            v_vec = recall_v + kv_off;
        } else {
            const uint k_row = pref_rows + tok_q_start + (ki - pref_plus_recall);
            const size_t kv_off = kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            k_vec = k_rot + kv_off;
            v_vec = v_buf + kv_off;
        }
        float partial = 0.0f;
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) partial += q_reg[r] * k_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                partial += q_vec[d] * k_vec[d];
            }
        }
        const float s = simd_sum(partial) * params.scale;
        const float prob = exp(s - m_val) * inv_sum;
        if (params.save_probs != 0u && lane == 0u) {
            attn_probs[prob_base + ki] = prob;
        }
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) out_reg[r] += prob * v_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                out_vec[d] += prob * v_vec[d];
            }
        }
    }
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) out_vec[d] = out_reg[r];
        }
    }
}

// ---------------------------------------------------------------------------
// 28a. 3-Region SWA + Recall Attention Backward: dQ + dot_pd (ADR-0006)
//      Grid: tg_grid = (seq_rows, n_heads, num_seqs), tg = (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void batched_swa_recall_attn_bwd_dq_f32(
    device const float* k_rot [[buffer(0)]],
    device const float* v_buf [[buffer(1)]],
    device const float* recall_k [[buffer(2)]],
    device const float* recall_v [[buffer(3)]],
    device const uint* meta_sel_counts [[buffer(4)]],
    device const uint* meta_sel_blocks [[buffer(5)]],
    device const float* attn_probs [[buffer(6)]],
    device const float* ctx_buf [[buffer(7)]],
    device const float* d_ctx [[buffer(8)]],
    device float* dq [[buffer(9)]],
    device float* dot_pd_out [[buffer(10)]],
    constant BatchedSwaRecallAttnParams& params [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg_id.x;
    const uint head = tg_id.y;
    const uint s_idx = tg_id.z;
    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    if (row >= seq_rows || head >= params.n_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint group_size = n_heads / n_kv_heads;
    const uint kv_h = head / group_size;
    const uint max_keys = params.prefix_len + params.max_k * params.meta_stride + params.swa_window + 1u;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_heads * (size_t)head_dim;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t recall_seq_rows = (size_t)params.max_elig_blocks * (size_t)params.meta_stride;
    const size_t recall_seq_base = (size_t)s_idx * recall_seq_rows * (size_t)n_kv_heads * (size_t)head_dim;

    const size_t q_row_off = q_seq_base + ((size_t)row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
    device const float* do_vec = d_ctx + q_row_off;
    device const float* ctx_vec = ctx_buf + q_row_off;
    device float* dq_vec = dq + q_row_off;

    const size_t prob_base =
        (((size_t)s_idx * (size_t)n_heads + (size_t)head) * (size_t)seq_rows + (size_t)row) * (size_t)max_keys;

    float do_reg[8];
    float dq_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    float dot_pd_partial = 0.0f;
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            const float dv_val = (d < head_dim) ? do_vec[d] : 0.0f;
            do_reg[r] = dv_val;
            dq_reg[r] = 0.0f;
            if (d < head_dim) dot_pd_partial += dv_val * ctx_vec[d];
        }
    } else {
        for (uint d = lane; d < head_dim; d += 32u) {
            dot_pd_partial += do_vec[d] * ctx_vec[d];
            dq_vec[d] = 0.0f;
        }
    }
    const float dot_pd = simd_sum(dot_pd_partial);
    if (lane == 0u) {
        dot_pd_out[((size_t)s_idx * (size_t)seq_rows + (size_t)row) * (size_t)n_heads + (size_t)head] = dot_pd;
    }

    const bool is_pref = (row < pref_rows);
    uint k_chunk = 0u;
    uint num_pref_keys = 0u;
    uint g_meta = 0u;
    uint num_recall_keys = 0u;
    uint tok_q_start = 0u;
    uint num_tok_keys = 0u;
    if (is_pref) {
        k_chunk = row / params.prefix_len;
        const uint r = row % params.prefix_len;
        num_pref_keys = r + 1u;
    } else {
        const uint p = row - pref_rows;
        k_chunk = p / params.chunk_size;
        num_pref_keys = params.prefix_len;
        g_meta = p / params.meta_stride;
        const uint sel_k = meta_sel_counts[(size_t)s_idx * (size_t)params.num_metas + (size_t)g_meta];
        num_recall_keys = sel_k * params.meta_stride;
        tok_q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
        num_tok_keys = p - tok_q_start + 1u;
    }
    const uint pref_plus_recall = num_pref_keys + num_recall_keys;
    const uint total_keys = pref_plus_recall + num_tok_keys;
    const uint pref_key_base = k_chunk * params.prefix_len;
    const size_t meta_blk_base = ((size_t)s_idx * (size_t)params.num_metas + (size_t)g_meta) * (size_t)params.max_k;

    for (uint ki = 0u; ki < total_keys; ++ki) {
        device const float* k_vec;
        device const float* v_vec;
        if (ki < num_pref_keys) {
            const uint k_row = pref_key_base + ki;
            const size_t kv_off = kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            k_vec = k_rot + kv_off;
            v_vec = v_buf + kv_off;
        } else if (ki < pref_plus_recall) {
            const uint ri = ki - num_pref_keys;
            const uint bi = ri / params.meta_stride;
            const uint b = ri % params.meta_stride;
            const uint m = meta_sel_blocks[meta_blk_base + (size_t)bi];
            const size_t r_row = (size_t)m * (size_t)params.meta_stride + (size_t)b;
            const size_t kv_off = recall_seq_base + (r_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            k_vec = recall_k + kv_off;
            v_vec = recall_v + kv_off;
        } else {
            const uint k_row = pref_rows + tok_q_start + (ki - pref_plus_recall);
            const size_t kv_off = kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
            k_vec = k_rot + kv_off;
            v_vec = v_buf + kv_off;
        }
        const float prob = attn_probs[prob_base + ki];

        float dp_partial = 0.0f;
        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) dp_partial += do_reg[r] * v_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                dp_partial += do_vec[d] * v_vec[d];
            }
        }
        const float dp = simd_sum(dp_partial);
        const float d_score = prob * (dp - dot_pd) * params.scale;

        if (n_regs > 0u) {
            for (uint r = 0u; r < n_regs; ++r) {
                const uint d = lane + r * 32u;
                if (d < head_dim) dq_reg[r] += d_score * k_vec[d];
            }
        } else {
            for (uint d = lane; d < head_dim; d += 32u) {
                dq_vec[d] += d_score * k_vec[d];
            }
        }
    }

    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) dq_vec[d] = dq_reg[r];
        }
    }
}

// ---------------------------------------------------------------------------
// 28b. 3-Region SWA + Recall Attention Backward: dK + dV for Region 1 (Prefix)
//      and Region 3 (SWA Tokens) — Zero Atomics! (ADR-0006)
//      Grid: tg_grid = (seq_rows, n_kv_heads, num_seqs), tg = (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void batched_swa_recall_attn_bwd_dkv_f32(
    device const float* q_rot [[buffer(0)]],
    device const float* v_buf [[buffer(1)]],
    device const uint* meta_sel_counts [[buffer(2)]],
    device const float* attn_probs [[buffer(3)]],
    device const float* d_ctx [[buffer(4)]],
    device const float* dot_pd_buf [[buffer(5)]],
    device float* dk [[buffer(6)]],
    device float* dv [[buffer(7)]],
    constant BatchedSwaRecallAttnParams& params [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint k_row = tg_id.x;
    const uint kv_h = tg_id.y;
    const uint s_idx = tg_id.z;
    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    if (k_row >= seq_rows || kv_h >= params.n_kv_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint group_size = n_heads / n_kv_heads;
    const uint max_keys = params.prefix_len + params.max_k * params.meta_stride + params.swa_window + 1u;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_heads * (size_t)head_dim;
    const size_t kv_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t kv_row_off = kv_seq_base + ((size_t)k_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
    device const float* v_vec = v_buf + kv_row_off;
    device float* dk_vec = dk + kv_row_off;
    device float* dv_vec = dv + kv_row_off;

    float v_reg[8];
    float dk_reg[8];
    float dv_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            v_reg[r] = (d < head_dim) ? v_vec[d] : 0.0f;
            dk_reg[r] = 0.0f;
            dv_reg[r] = 0.0f;
        }
    } else {
        for (uint d = lane; d < head_dim; d += 32u) {
            dk_vec[d] = 0.0f;
            dv_vec[d] = 0.0f;
        }
    }

    const bool is_pref_key = (k_row < pref_rows);

    for (uint h_off = 0u; h_off < group_size; ++h_off) {
        const uint head = kv_h * group_size + h_off;
        const size_t head_prob_base =
            ((size_t)s_idx * (size_t)n_heads + (size_t)head) * (size_t)seq_rows * (size_t)max_keys;

        if (is_pref_key) {
            const uint k_chunk = k_row / params.prefix_len;
            const uint kr = k_row % params.prefix_len;

            for (uint qr = kr; qr < params.prefix_len; ++qr) {
                const uint q_row = k_chunk * params.prefix_len + qr;
                const size_t q_row_off = q_seq_base + ((size_t)q_row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
                device const float* q_vec = q_rot + q_row_off;
                device const float* do_vec = d_ctx + q_row_off;
                const float prob = attn_probs[head_prob_base + (size_t)q_row * (size_t)max_keys + (size_t)kr];
                const float dot_pd = dot_pd_buf[((size_t)s_idx * (size_t)seq_rows + (size_t)q_row) * (size_t)n_heads + (size_t)head];

                float dp_partial = 0.0f;
                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) dp_partial += do_vec[d] * v_reg[r];
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) dp_partial += do_vec[d] * v_vec[d];
                }
                const float d_score = prob * (simd_sum(dp_partial) - dot_pd) * params.scale;

                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) {
                            dv_reg[r] += prob * do_vec[d];
                            dk_reg[r] += d_score * q_vec[d];
                        }
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) {
                        dv_vec[d] += prob * do_vec[d];
                        dk_vec[d] += d_score * q_vec[d];
                    }
                }
            }

            const uint p_start = k_chunk * params.chunk_size;
            const uint p_end = min(params.num_tokens, (k_chunk + 1u) * params.chunk_size);
            for (uint p = p_start; p < p_end; ++p) {
                const uint q_row = pref_rows + p;
                const size_t q_row_off = q_seq_base + ((size_t)q_row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
                device const float* q_vec = q_rot + q_row_off;
                device const float* do_vec = d_ctx + q_row_off;
                const float prob = attn_probs[head_prob_base + (size_t)q_row * (size_t)max_keys + (size_t)kr];
                const float dot_pd = dot_pd_buf[((size_t)s_idx * (size_t)seq_rows + (size_t)q_row) * (size_t)n_heads + (size_t)head];

                float dp_partial = 0.0f;
                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) dp_partial += do_vec[d] * v_reg[r];
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) dp_partial += do_vec[d] * v_vec[d];
                }
                const float d_score = prob * (simd_sum(dp_partial) - dot_pd) * params.scale;

                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) {
                            dv_reg[r] += prob * do_vec[d];
                            dk_reg[r] += d_score * q_vec[d];
                        }
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) {
                        dv_vec[d] += prob * do_vec[d];
                        dk_vec[d] += d_score * q_vec[d];
                    }
                }
            }
        } else {
            const uint q_pos = k_row - pref_rows;
            const uint p_end_excl = min(params.num_tokens, q_pos + params.swa_window + 1u);
            for (uint p = q_pos; p < p_end_excl; ++p) {
                const uint q_row = pref_rows + p;
                const uint g_meta = p / params.meta_stride;
                const uint sel_k = meta_sel_counts[(size_t)s_idx * (size_t)params.num_metas + (size_t)g_meta];
                const uint p_q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
                const uint prob_ki = params.prefix_len + sel_k * params.meta_stride + (q_pos - p_q_start);
                const size_t q_row_off = q_seq_base + ((size_t)q_row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
                device const float* q_vec = q_rot + q_row_off;
                device const float* do_vec = d_ctx + q_row_off;
                const float prob = attn_probs[head_prob_base + (size_t)q_row * (size_t)max_keys + (size_t)prob_ki];
                const float dot_pd = dot_pd_buf[((size_t)s_idx * (size_t)seq_rows + (size_t)q_row) * (size_t)n_heads + (size_t)head];

                float dp_partial = 0.0f;
                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) dp_partial += do_vec[d] * v_reg[r];
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) dp_partial += do_vec[d] * v_vec[d];
                }
                const float d_score = prob * (simd_sum(dp_partial) - dot_pd) * params.scale;

                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) {
                            dv_reg[r] += prob * do_vec[d];
                            dk_reg[r] += d_score * q_vec[d];
                        }
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) {
                        dv_vec[d] += prob * do_vec[d];
                        dk_vec[d] += d_score * q_vec[d];
                    }
                }
            }
        }
    }

    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) {
                dk_vec[d] = dk_reg[r];
                dv_vec[d] = dv_reg[r];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 28c. 3-Region SWA + Recall Attention Backward: dK_recall + dV_recall
//      for Region 2 (Selected Historical Fine Blocks) — Zero Atomics! (ADR-0006)
//      Grid: tg_grid = (max_elig_blocks * meta_stride, n_kv_heads, num_seqs), tg = (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void batched_swa_recall_attn_bwd_drecall_kv_f32(
    device const float* q_rot [[buffer(0)]],
    device const float* recall_v [[buffer(1)]],
    device const uint* meta_sel_counts [[buffer(2)]],
    device const uint* meta_sel_blocks [[buffer(3)]],
    device const float* attn_probs [[buffer(4)]],
    device const float* d_ctx [[buffer(5)]],
    device const float* dot_pd_buf [[buffer(6)]],
    device float* d_recall_k [[buffer(7)]],
    device float* d_recall_v [[buffer(8)]],
    constant BatchedSwaRecallAttnParams& params [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r_row = tg_id.x;
    const uint kv_h = tg_id.y;
    const uint s_idx = tg_id.z;
    const uint recall_seq_rows = params.max_elig_blocks * params.meta_stride;
    if (r_row >= recall_seq_rows || kv_h >= params.n_kv_heads || s_idx >= params.num_seqs) {
        return;
    }

    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    const uint head_dim = params.head_dim;
    const uint n_heads = params.n_heads;
    const uint n_kv_heads = params.n_kv_heads;
    const uint group_size = n_heads / n_kv_heads;
    const uint max_keys = params.prefix_len + params.max_k * params.meta_stride + params.swa_window + 1u;

    const uint m_blk = r_row / params.meta_stride;
    const uint b_tok = r_row % params.meta_stride;

    const size_t q_seq_base = (size_t)s_idx * (size_t)seq_rows * (size_t)n_heads * (size_t)head_dim;
    const size_t recall_seq_base = (size_t)s_idx * (size_t)recall_seq_rows * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t rv_row_off = recall_seq_base + ((size_t)r_row * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
    device const float* v_vec = recall_v + rv_row_off;
    device float* dk_vec = d_recall_k + rv_row_off;
    device float* dv_vec = d_recall_v + rv_row_off;

    float v_reg[8];
    float dk_reg[8];
    float dv_reg[8];
    const uint n_regs = (head_dim <= 256u) ? ((head_dim + 31u) >> 5) : 0u;
    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            v_reg[r] = (d < head_dim) ? v_vec[d] : 0.0f;
            dk_reg[r] = 0.0f;
            dv_reg[r] = 0.0f;
        }
    } else {
        for (uint d = lane; d < head_dim; d += 32u) {
            dk_vec[d] = 0.0f;
            dv_vec[d] = 0.0f;
        }
    }

    for (uint g = 0u; g < params.num_metas; ++g) {
        const uint sel_k = meta_sel_counts[(size_t)s_idx * (size_t)params.num_metas + (size_t)g];
        if (sel_k == 0u) continue;
        const size_t blk_base = ((size_t)s_idx * (size_t)params.num_metas + (size_t)g) * (size_t)params.max_k;
        uint found_bi = 0xFFFFFFFFu;
        for (uint bi = 0u; bi < sel_k; ++bi) {
            if (meta_sel_blocks[blk_base + (size_t)bi] == m_blk) {
                found_bi = bi;
                break;
            }
        }
        if (found_bi == 0xFFFFFFFFu) continue;

        const uint prob_ki = params.prefix_len + found_bi * params.meta_stride + b_tok;
        const uint p_start = g * params.meta_stride;
        const uint p_end = min(params.num_tokens, (g + 1u) * params.meta_stride);

        for (uint h_off = 0u; h_off < group_size; ++h_off) {
            const uint head = kv_h * group_size + h_off;
            const size_t head_prob_base =
                ((size_t)s_idx * (size_t)n_heads + (size_t)head) * (size_t)seq_rows * (size_t)max_keys;

            for (uint p = p_start; p < p_end; ++p) {
                const uint q_row = pref_rows + p;
                const size_t q_row_off = q_seq_base + ((size_t)q_row * (size_t)n_heads + (size_t)head) * (size_t)head_dim;
                device const float* q_vec = q_rot + q_row_off;
                device const float* do_vec = d_ctx + q_row_off;
                const float prob = attn_probs[head_prob_base + (size_t)q_row * (size_t)max_keys + (size_t)prob_ki];
                const float dot_pd = dot_pd_buf[((size_t)s_idx * (size_t)seq_rows + (size_t)q_row) * (size_t)n_heads + (size_t)head];

                float dp_partial = 0.0f;
                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) dp_partial += do_vec[d] * v_reg[r];
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) dp_partial += do_vec[d] * v_vec[d];
                }
                const float d_score = prob * (simd_sum(dp_partial) - dot_pd) * params.scale;

                if (n_regs > 0u) {
                    for (uint r = 0u; r < n_regs; ++r) {
                        const uint d = lane + r * 32u;
                        if (d < head_dim) {
                            dv_reg[r] += prob * do_vec[d];
                            dk_reg[r] += d_score * q_vec[d];
                        }
                    }
                } else {
                    for (uint d = lane; d < head_dim; d += 32u) {
                        dv_vec[d] += prob * do_vec[d];
                        dk_vec[d] += d_score * q_vec[d];
                    }
                }
            }
        }
    }

    if (n_regs > 0u) {
        for (uint r = 0u; r < n_regs; ++r) {
            const uint d = lane + r * 32u;
            if (d < head_dim) {
                dk_vec[d] = dk_reg[r];
                dv_vec[d] = dv_reg[r];
            }
        }
    }
}


// ---------------------------------------------------------------------------
// Teacher Block-Aggregated Attention Reduction (ADR-0007 Lightning Indexer KL)
//   Reduces dense teacher causal `attn_probs [B, H, T*(T+1)/2]` into block-level
//   attention distribution `out_block_attn [B, num_metas, num_metas]` for strictly
//   past blocks `m_blk < g_meta`:
//   P_teacher(g_meta -> m_blk) (+)= weight * mean_{q in g_meta} sum_{h, k in m_blk} attn_probs[h, q, k]
// ---------------------------------------------------------------------------

kernel void teacher_block_attn_reduce_f32(
    device const float* attn_probs [[buffer(0)]],
    device float* out_block_attn [[buffer(1)]],
    constant TeacherBlockAttnParams& params [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint m_blk = gid.x;
    const uint g_meta = gid.y;
    const uint s_idx = gid.z;
    if (m_blk >= params.num_metas || g_meta >= params.num_metas || s_idx >= params.num_seqs) {
        return;
    }
    const size_t out_idx = ((size_t)s_idx * (size_t)params.num_metas + (size_t)g_meta) * (size_t)params.num_metas + (size_t)m_blk;
    if (m_blk >= g_meta) {
        if (params.accumulate == 0u) {
            out_block_attn[out_idx] = 0.0f;
        }
        return;
    }

    const uint q_start = g_meta * params.meta_stride;
    const uint q_end = min(params.seq_len, q_start + params.meta_stride);
    const uint k_start = m_blk * params.meta_stride;
    const uint k_end = min(params.seq_len, k_start + params.meta_stride);
    if (q_start >= q_end || k_start >= k_end) {
        if (params.accumulate == 0u) {
            out_block_attn[out_idx] = 0.0f;
        }
        return;
    }

    const size_t tri_per_head = (size_t)params.seq_len * (size_t)(params.seq_len + 1u) / 2u;
    float sum = 0.0f;
    for (uint h = 0u; h < params.n_heads; ++h) {
        const size_t head_base = ((size_t)s_idx * (size_t)params.n_heads + (size_t)h) * tri_per_head;
        for (uint q = q_start; q < q_end; ++q) {
            const size_t row_off = head_base + (size_t)q * (size_t)(q + 1u) / 2u;
            for (uint k = k_start; k < k_end; ++k) {
                sum += attn_probs[row_off + (size_t)k];
            }
        }
    }
    const float val = (sum / float(q_end - q_start)) * params.weight;
    if (params.accumulate != 0u) {
        out_block_attn[out_idx] += val;
    } else {
        out_block_attn[out_idx] = val;
    }
}

// ===========================================================================
// Heterogeneous PHOTON Training Kernels:
//   - Gated DeltaNet (GDN): Causal Depthwise Conv1D + SiLU, Gate Prep,
//     Chunk-Checkpointed DeltaNet Recurrence (Fwd + Exact Adjoint Bwd),
//     Per-Head Gated RMSNorm (Fwd + Exact Bwd)
//   - Full-Attention Output Gate: Split Q/Gate, Merge dQ/dGate, Sigmoid Gate
//   - Batched Partial RoPE: Standard, Split-Region SWA, and Recall-Block
// ===========================================================================

static inline float train_stable_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -3.0f) {
        // For x < -3.0f, u = exp(x) < 0.05f; avoid cancellation/log rounding in log(1.0f + u).
        const float u = exp(x);
        return u * fma(u, fma(u, fma(u, fma(u, 0.2f, -0.25f), 1.0f / 3.0f), -0.5f), 1.0f);
    }
    return log(1.0f + exp(x));
}

// ---------------------------------------------------------------------------
// 29. GDN Causal Depthwise Conv1D + SiLU Forward
//     - qkv_raw:  [B, T, conv_dim]
//     - conv_w:   [conv_dim, K] (1 <= K <= 8; slot j=K-1 multiplies current t)
//     - qkv_silu: [B, T, conv_dim]
//     - conv_pre: [B, T, conv_dim] (pre-SiLU saved for exact backward)
//     Grid: (conv_dim, T, B)
// ---------------------------------------------------------------------------

kernel void gdn_conv1d_silu_fwd_f32(
    device const float* qkv_raw [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* qkv_silu [[buffer(2)]],
    device float* conv_pre [[buffer(3)]],
    constant GdnConvTrainParams& params [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= params.conv_dim || t >= params.seq_len || b >= params.num_seqs) {
        return;
    }

    const uint K = params.kernel_size;
    const size_t w_base = (size_t)c * (size_t)K;
    const size_t seq_base = (size_t)b * (size_t)params.seq_len * (size_t)params.conv_dim;

    float acc = 0.0f;
    for (uint j = 0u; j < K; ++j) {
        const uint lag = (K - 1u) - j;
        if (t >= lag) {
            const float x_val = qkv_raw[seq_base + (size_t)(t - lag) * (size_t)params.conv_dim + (size_t)c];
            acc += conv_w[w_base + (size_t)j] * x_val;
        }
    }

    const size_t out_idx = seq_base + (size_t)t * (size_t)params.conv_dim + (size_t)c;
    conv_pre[out_idx] = acc;
    const float sig = 1.0f / (1.0f + exp(-acc));
    qkv_silu[out_idx] = acc * sig;
}

// ---------------------------------------------------------------------------
// 30a. GDN Causal Depthwise Conv1D + SiLU Backward: d_qkv_raw (Zero Atomics)
//      Grid: (conv_dim, T, B)
// ---------------------------------------------------------------------------

kernel void gdn_conv1d_silu_bwd_dx_f32(
    device const float* conv_pre [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device const float* d_qkv_silu [[buffer(2)]],
    device float* d_qkv_raw [[buffer(3)]],
    constant GdnConvTrainParams& params [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= params.conv_dim || t >= params.seq_len || b >= params.num_seqs) {
        return;
    }

    const uint K = params.kernel_size;
    const size_t w_base = (size_t)c * (size_t)K;
    const size_t seq_base = (size_t)b * (size_t)params.seq_len * (size_t)params.conv_dim;

    float acc = 0.0f;
    for (uint lag = 0u; lag < K; ++lag) {
        const uint t_out = t + lag;
        if (t_out < params.seq_len) {
            const size_t idx = seq_base + (size_t)t_out * (size_t)params.conv_dim + (size_t)c;
            const float u = conv_pre[idx];
            const float sig = 1.0f / (1.0f + exp(-u));
            const float dsilu = sig * (1.0f + u * (1.0f - sig));
            const float d_pre = d_qkv_silu[idx] * dsilu;
            const uint j = (K - 1u) - lag;
            acc += conv_w[w_base + (size_t)j] * d_pre;
        }
    }

    const size_t dst_idx = seq_base + (size_t)t * (size_t)params.conv_dim + (size_t)c;
    d_qkv_raw[dst_idx] = (params.accumulate_dx != 0u) ? (d_qkv_raw[dst_idx] + acc) : acc;
}

// ---------------------------------------------------------------------------
// 30b. GDN Causal Depthwise Conv1D + SiLU Backward: d_conv_w (Deterministic, Zero Atomics)
//      4 SIMD-groups (128 threads) per 32 consecutive channels x 1 tap j.
//      Grid: tg_grid = (ceil(conv_dim / 32), K, 1), tg = (128, 1, 1).
// ---------------------------------------------------------------------------

kernel void gdn_conv1d_silu_bwd_dw_f32(
    device const float* qkv_raw [[buffer(0)]],
    device const float* conv_pre [[buffer(1)]],
    device const float* d_qkv_silu [[buffer(2)]],
    device float* d_conv_w [[buffer(3)]],
    constant GdnConvTrainParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[4][32];

    const uint c = tg_id.x * 32u + simd_lane;
    const uint j = tg_id.y;
    const uint K = params.kernel_size;
    if (j >= K) {
        return;
    }

    const uint lag = (K - 1u) - j;
    float acc = 0.0f;
    if (c < params.conv_dim && params.seq_len > lag) {
        const uint valid_t = params.seq_len - lag;
        const size_t total_pairs = (size_t)params.num_seqs * (size_t)valid_t;
        for (size_t idx = (size_t)simd_id; idx < total_pairs; idx += 4u) {
            const size_t b = idx / (size_t)valid_t;
            const size_t t = (size_t)lag + (idx % (size_t)valid_t);
            const size_t seq_base = b * (size_t)params.seq_len * (size_t)params.conv_dim;
            const size_t out_off = seq_base + t * (size_t)params.conv_dim + (size_t)c;
            const size_t in_off = seq_base + (t - (size_t)lag) * (size_t)params.conv_dim + (size_t)c;
            const float u = conv_pre[out_off];
            const float sig = 1.0f / (1.0f + exp(-u));
            const float dsilu = sig * (1.0f + u * (1.0f - sig));
            acc += (d_qkv_silu[out_off] * dsilu) * qkv_raw[in_off];
        }
    }

    partial[simd_id][simd_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && c < params.conv_dim) {
        const float total =
            (partial[0][simd_lane] + partial[1][simd_lane]) +
            (partial[2][simd_lane] + partial[3][simd_lane]);
        const size_t w_idx = (size_t)c * (size_t)K + (size_t)j;
        d_conv_w[w_idx] = (params.accumulate_dw != 0u) ? (d_conv_w[w_idx] + total) : total;
    }
}

// ---------------------------------------------------------------------------
// 31. GDN Gate Prep Forward & Exact Backward
//     Forward:
//       x = a + dt_bias[h]
//       sp = (x > 20) ? x : log(1 + exp(x))
//       g = -exp(a_log[h]) * sp
//       beta = sigmoid(b)
//     Backward:
//       1 threadgroup (256 threads) per value head h in [0..H_v):
//       writes d_a, d_b and deterministically reduces d_a_log[h], d_dt_bias[h].
// ---------------------------------------------------------------------------

kernel void gdn_gate_prep_fwd_f32(
    device const float* a_in [[buffer(0)]],
    device const float* b_in [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float* g_out [[buffer(4)]],
    device float* beta_out [[buffer(5)]],
    constant GdnGatePrepParams& params [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint h = gid.x;
    const uint r = gid.y;
    if (h >= params.num_v_heads || r >= params.rows) {
        return;
    }

    const size_t idx = (size_t)r * (size_t)params.num_v_heads + (size_t)h;
    const float x = a_in[idx] + dt_bias[h];
    const float sp = train_stable_softplus_f32(x);
    g_out[idx] = -exp(a_log[h]) * sp;
    beta_out[idx] = 1.0f / (1.0f + exp(-b_in[idx]));
}

kernel void gdn_gate_prep_bwd_f32(
    device const float* a_in [[buffer(0)]],
    device const float* b_in [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* d_g [[buffer(4)]],
    device const float* d_beta [[buffer(5)]],
    device float* d_a [[buffer(6)]],
    device float* d_b [[buffer(7)]],
    device float* d_a_log [[buffer(8)]],
    device float* d_dt_bias [[buffer(9)]],
    constant GdnGatePrepParams& params [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint h = tg_id;
    if (h >= params.num_v_heads) {
        return;
    }

    threadgroup float sg_alog[32];
    threadgroup float sg_dt[32];

    const float ea = exp(a_log[h]);
    const float dt_b = dt_bias[h];
    const bool accum_dx = ((params.accumulate_dx & 1u) != 0u);
    const bool accum_dw = ((params.flags & 1u) != 0u);
    const bool write_alog = ((params.flags & 2u) != 0u);
    const bool write_dt = ((params.flags & 4u) != 0u);

    float local_d_alog = 0.0f;
    float local_d_dt = 0.0f;

    for (uint r = tid; r < params.rows; r += tg_size) {
        const size_t idx = (size_t)r * (size_t)params.num_v_heads + (size_t)h;
        const float x = a_in[idx] + dt_b;
        const float sp = train_stable_softplus_f32(x);
        const float sig_x = (x > 20.0f) ? 1.0f : (1.0f / (1.0f + exp(-x)));
        const float dg = d_g[idx];
        const float d_x = dg * (-ea) * sig_x;

        d_a[idx] = accum_dx ? (d_a[idx] + d_x) : d_x;
        local_d_dt += d_x;
        local_d_alog += dg * (-ea * sp);

        const float sig_b = 1.0f / (1.0f + exp(-b_in[idx]));
        const float d_b_val = d_beta[idx] * sig_b * (1.0f - sig_b);
        d_b[idx] = accum_dx ? (d_b[idx] + d_b_val) : d_b_val;
    }

    const float s_alog = simd_sum(local_d_alog);
    const float s_dt = simd_sum(local_d_dt);
    if (simd_lane == 0u) {
        sg_alog[simd_id] = s_alog;
        sg_dt[simd_id] = s_dt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v_alog = (simd_lane < simd_groups) ? sg_alog[simd_lane] : 0.0f;
        const float v_dt = (simd_lane < simd_groups) ? sg_dt[simd_lane] : 0.0f;
        const float tot_alog = simd_sum(v_alog);
        const float tot_dt = simd_sum(v_dt);
        if (simd_lane == 0u) {
            if (write_alog) {
                d_a_log[h] = accum_dw ? (d_a_log[h] + tot_alog) : tot_alog;
            }
            if (write_dt) {
                d_dt_bias[h] = accum_dw ? (d_dt_bias[h] + tot_dt) : tot_dt;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 32. GDN DeltaNet Recurrence Forward (Register-Resident, Chunk-Checkpointed)
//     1 threadgroup (512 threads = 16 SIMD-groups) per (h_v, b).
//     Supports arbitrary 1 <= d_k <= 128, 1 <= d_v <= 128, any H_v % H_k == 0.
//     State S[d_k, d_v] stays 100% register-resident across all T steps (`s_reg[32]`,
//     4 row segments x 128 columns), writing S_ckpt[b, chunk, h_v, d_k, d_v] every C steps.
//     Total threadgroup memory: ~3.1 KiB (<= 32 KiB limit).
// ---------------------------------------------------------------------------

kernel void gdn_recurrence_fwd_f32(
    device const float* qkv_silu [[buffer(0)]],
    device const float* g_in [[buffer(1)]],
    device const float* beta_in [[buffer(2)]],
    device float* o_out [[buffer(3)]],
    device float* s_ckpt [[buffer(4)]],
    constant GdnRecurrenceParams& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint h_v = tg_id.x;
    const uint b = tg_id.y;
    if (h_v >= params.num_v_heads || b >= params.num_seqs || params.seq_len == 0u) {
        return;
    }

    const uint T = params.seq_len;
    const uint H_k = params.num_k_heads;
    const uint H_v = params.num_v_heads;
    const uint d_k = params.key_head_dim;
    const uint d_v = params.val_head_dim;
    const uint key_dim = H_k * d_k;
    const uint val_dim = H_v * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = H_v / H_k;
    const uint h_k = h_v / gva_ratio;
    const uint num_chunks = (T + params.chunk_size - 1u) / params.chunk_size;

    const uint col = lid & 127u;
    const uint seg = lid >> 7; // 0..3
    const uint r0 = seg * 32u;
    const uint k_end = (r0 < d_k) ? min(32u, d_k - r0) : 0u;

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float tg_col_red[4][128];
    threadgroup float tg_sg[8];

    float s_reg[32];
    for (uint k = 0u; k < 32u; ++k) {
        s_reg[k] = 0.0f;
    }

    for (uint t = 0u; t < T; ++t) {
        // Save chunk-boundary checkpoint BEFORE step t
        if (params.save_ckpt != 0u && (t % params.chunk_size) == 0u) {
            const uint chunk_idx = t / params.chunk_size;
            device float* ckpt_h = s_ckpt +
                ((((size_t)b * (size_t)num_chunks + (size_t)chunk_idx) * (size_t)H_v + (size_t)h_v) *
                 (size_t)d_k * (size_t)d_v);
            if (col < d_v) {
                for (uint k = 0u; k < k_end; ++k) {
                    ckpt_h[(size_t)(r0 + k) * (size_t)d_v + (size_t)col] = s_reg[k];
                }
            }
        }

        const size_t row_idx = (size_t)b * (size_t)T + (size_t)t;
        device const float* qkv_t = qkv_silu + row_idx * (size_t)conv_dim;
        device const float* q_ptr = qkv_t + (size_t)h_k * (size_t)d_k;
        device const float* k_ptr = qkv_t + (size_t)key_dim + (size_t)h_k * (size_t)d_k;
        device const float* v_ptr = qkv_t + (size_t)(2u * key_dim) + (size_t)h_v * (size_t)d_v;

        // 1. L2-normalize Q (with q_scale) & K across first 128 threads (SGs 0..3)
        if (lid < 128u) {
            const float qv = (lid < d_k) ? q_ptr[lid] : 0.0f;
            const float kv = (lid < d_k) ? k_ptr[lid] : 0.0f;
            const float rq = simd_sum(qv * qv);
            const float rk = simd_sum(kv * kv);
            if (simd_lane == 0u) {
                tg_sg[simd_id] = rq;
                tg_sg[4u + simd_id] = rk;
            }
            sq[lid] = qv;
            sk[lid] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < 128u) {
            const float tot_q = (tg_sg[0] + tg_sg[1]) + (tg_sg[2] + tg_sg[3]);
            const float tot_k = (tg_sg[4] + tg_sg[5]) + (tg_sg[6] + tg_sg[7]);
            const float inv_q = rsqrt(tot_q + params.eps) * params.q_scale;
            const float inv_k = rsqrt(tot_k + params.eps);
            sq[lid] *= inv_q;
            sk[lid] *= inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. DeltaNet state decay, prediction, delta update, and output readout
        const size_t gb_idx = row_idx * (size_t)H_v + (size_t)h_v;
        const float decay = exp(g_in[gb_idx]);
        const float beta = beta_in[gb_idx];

        float kv_part = 0.0f;
        if (col < d_v) {
            for (uint k = 0u; k < k_end; ++k) {
                const float sv = s_reg[k] * decay;
                s_reg[k] = sv;
                kv_part = fma(sv, sk[r0 + k], kv_part);
            }
        }
        tg_col_red[seg][col] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem =
            (tg_col_red[0][col] + tg_col_red[1][col]) +
            (tg_col_red[2][col] + tg_col_red[3][col]);
        const float delta_j = (col < d_v) ? ((v_ptr[col] - kv_mem) * beta) : 0.0f;

        float o_part = 0.0f;
        if (col < d_v) {
            for (uint k = 0u; k < k_end; ++k) {
                const float s_new = fma(sk[r0 + k], delta_j, s_reg[k]);
                s_reg[k] = s_new;
                o_part = fma(s_new, sq[r0 + k], o_part);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_col_red[seg][col] = o_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (seg == 0u && col < d_v) {
            const float o_j =
                (tg_col_red[0][col] + tg_col_red[1][col]) +
                (tg_col_red[2][col] + tg_col_red[3][col]);
            o_out[row_idx * (size_t)val_dim + (size_t)h_v * (size_t)d_v + (size_t)col] = o_j;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 33a. GDN DeltaNet Recurrence Backward Pass 1 (Per-Value-Head Reverse Adjoint)
//      1 threadgroup (512 threads = 16 SIMD-groups) per (h_v, b).
//      Reconstructs intra-chunk S_dec from S_ckpt via sub-chunks of length <= 8
//      (stored in state_scratch[B, H_v, sub_c, d_k, d_v]), NEVER dividing by decay.
//      Writes exact d_v into d_qkv_silu, d_g, d_beta, and per-head dq_hat_hv / dk_hat_hv.
//      100% deterministic, ZERO atomics! Total TG memory: ~15.1 KiB (<= 32 KiB limit).
// ---------------------------------------------------------------------------

kernel void gdn_recurrence_bwd_heads_f32(
    device const float* qkv_silu [[buffer(0)]],
    device const float* g_in [[buffer(1)]],
    device const float* beta_in [[buffer(2)]],
    device const float* s_ckpt [[buffer(3)]],
    device const float* d_o [[buffer(4)]],
    device float* state_scratch [[buffer(5)]],
    device float* dq_hat_hv [[buffer(6)]],
    device float* dk_hat_hv [[buffer(7)]],
    device float* d_qkv_silu [[buffer(8)]],
    device float* d_g_out [[buffer(9)]],
    device float* d_beta_out [[buffer(10)]],
    constant GdnRecurrenceParams& params [[buffer(11)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint h_v = tg_id.x;
    const uint b = tg_id.y;
    if (h_v >= params.num_v_heads || b >= params.num_seqs || params.seq_len == 0u) {
        return;
    }

    const uint T = params.seq_len;
    const uint H_k = params.num_k_heads;
    const uint H_v = params.num_v_heads;
    const uint d_k = params.key_head_dim;
    const uint d_v = params.val_head_dim;
    const uint key_dim = H_k * d_k;
    const uint val_dim = H_v * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = H_v / H_k;
    const uint h_k = h_v / gva_ratio;
    const uint chunk_size = params.chunk_size;
    const uint sub_c = params.sub_chunk_size; // <= 8
    const uint num_chunks = (T + chunk_size - 1u) / chunk_size;

    const uint col = lid & 127u;
    const uint seg = lid >> 7;      // 0..3
    const uint col_sg = col >> 5;   // 0..3
    const uint r0 = seg * 32u;
    const uint k_end = (r0 < d_k) ? min(32u, d_k - r0) : 0u;

    const size_t s_mat_elems = (size_t)d_k * (size_t)d_v;
    device float* s_hist_h = state_scratch +
        (((size_t)b * (size_t)H_v + (size_t)h_v) * (size_t)sub_c) * s_mat_elems;

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float tg_col_red[4][128];
    threadgroup float tg_dq_red[4][4][32];
    threadgroup float tg_dk_red[4][4][32];
    threadgroup float tg_sg[16];
    threadgroup float tg_delta[8][128];
    threadgroup float tg_diff[8][128];

    float s_reg[32];
    float ds_reg[32];
    for (uint k = 0u; k < 32u; ++k) {
        s_reg[k] = 0.0f;
        ds_reg[k] = 0.0f;
    }

    for (uint chunk_rev = 0u; chunk_rev < num_chunks; ++chunk_rev) {
        const uint chunk = num_chunks - 1u - chunk_rev;
        const uint t_chunk_start = chunk * chunk_size;
        const uint t_chunk_end = min(T, t_chunk_start + chunk_size);
        const uint chunk_len = t_chunk_end - t_chunk_start;
        const uint num_subs = (chunk_len + sub_c - 1u) / sub_c;

        device const float* ckpt_h = s_ckpt +
            ((((size_t)b * (size_t)num_chunks + (size_t)chunk) * (size_t)H_v + (size_t)h_v) * s_mat_elems);

        for (uint sub_rev = 0u; sub_rev < num_subs; ++sub_rev) {
            const uint sub = num_subs - 1u - sub_rev;
            const uint t_sub_start = t_chunk_start + sub * sub_c;
            const uint t_sub_end = min(t_chunk_end, t_sub_start + sub_c);
            const uint sub_len = t_sub_end - t_sub_start;

            // Step A: Load S_ckpt[b, chunk, h_v] into s_reg
            if (col < d_v) {
                for (uint k = 0u; k < k_end; ++k) {
                    s_reg[k] = ckpt_h[(size_t)(r0 + k) * (size_t)d_v + (size_t)col];
                }
            }

            // Step B: Fast-forward t_chunk_start .. t_sub_start - 1 in registers
            for (uint t = t_chunk_start; t < t_sub_start; ++t) {
                const size_t row_idx = (size_t)b * (size_t)T + (size_t)t;
                device const float* qkv_t = qkv_silu + row_idx * (size_t)conv_dim;
                device const float* k_ptr = qkv_t + (size_t)key_dim + (size_t)h_k * (size_t)d_k;
                device const float* v_ptr = qkv_t + (size_t)(2u * key_dim) + (size_t)h_v * (size_t)d_v;

                if (lid < 128u) {
                    const float kv = (lid < d_k) ? k_ptr[lid] : 0.0f;
                    const float rk = simd_sum(kv * kv);
                    if (simd_lane == 0u) tg_sg[simd_id] = rk;
                    sk[lid] = kv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lid < 128u) {
                    const float tot_k = (tg_sg[0] + tg_sg[1]) + (tg_sg[2] + tg_sg[3]);
                    sk[lid] *= rsqrt(tot_k + params.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const size_t gb_idx = row_idx * (size_t)H_v + (size_t)h_v;
                const float decay = exp(g_in[gb_idx]);
                const float beta = beta_in[gb_idx];

                float kv_part = 0.0f;
                if (col < d_v) {
                    for (uint k = 0u; k < k_end; ++k) {
                        const float sv = s_reg[k] * decay;
                        s_reg[k] = sv;
                        kv_part = fma(sv, sk[r0 + k], kv_part);
                    }
                }
                tg_col_red[seg][col] = kv_part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float kv_mem =
                    (tg_col_red[0][col] + tg_col_red[1][col]) +
                    (tg_col_red[2][col] + tg_col_red[3][col]);
                const float delta_j = (col < d_v) ? ((v_ptr[col] - kv_mem) * beta) : 0.0f;
                if (col < d_v) {
                    for (uint k = 0u; k < k_end; ++k) {
                        s_reg[k] = fma(sk[r0 + k], delta_j, s_reg[k]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Step C: Forward sub-chunk s = 0 .. sub_len - 1 saving S_dec, diff, delta
            for (uint s = 0u; s < sub_len; ++s) {
                const uint t = t_sub_start + s;
                const size_t row_idx = (size_t)b * (size_t)T + (size_t)t;
                device const float* qkv_t = qkv_silu + row_idx * (size_t)conv_dim;
                device const float* k_ptr = qkv_t + (size_t)key_dim + (size_t)h_k * (size_t)d_k;
                device const float* v_ptr = qkv_t + (size_t)(2u * key_dim) + (size_t)h_v * (size_t)d_v;

                if (lid < 128u) {
                    const float kv = (lid < d_k) ? k_ptr[lid] : 0.0f;
                    const float rk = simd_sum(kv * kv);
                    if (simd_lane == 0u) tg_sg[simd_id] = rk;
                    sk[lid] = kv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lid < 128u) {
                    const float tot_k = (tg_sg[0] + tg_sg[1]) + (tg_sg[2] + tg_sg[3]);
                    sk[lid] *= rsqrt(tot_k + params.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const size_t gb_idx = row_idx * (size_t)H_v + (size_t)h_v;
                const float decay = exp(g_in[gb_idx]);
                const float beta = beta_in[gb_idx];
                device float* s_dec_slot = s_hist_h + (size_t)s * s_mat_elems;

                float kv_part = 0.0f;
                if (col < d_v) {
                    for (uint k = 0u; k < k_end; ++k) {
                        const float sd = s_reg[k] * decay;
                        s_reg[k] = sd;
                        s_dec_slot[(size_t)(r0 + k) * (size_t)d_v + (size_t)col] = sd;
                        kv_part = fma(sd, sk[r0 + k], kv_part);
                    }
                }
                tg_col_red[seg][col] = kv_part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float kv_mem =
                    (tg_col_red[0][col] + tg_col_red[1][col]) +
                    (tg_col_red[2][col] + tg_col_red[3][col]);
                const float diff_j = (col < d_v) ? (v_ptr[col] - kv_mem) : 0.0f;
                const float delta_j = diff_j * beta;
                if (seg == 0u) {
                    tg_diff[s][col] = diff_j;
                    tg_delta[s][col] = delta_j;
                }
                if (col < d_v) {
                    for (uint k = 0u; k < k_end; ++k) {
                        s_reg[k] = fma(sk[r0 + k], delta_j, s_reg[k]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Step D: Reverse-time adjoint pass s = sub_len - 1 .. 0
            for (uint s_rev = 0u; s_rev < sub_len; ++s_rev) {
                const uint s = sub_len - 1u - s_rev;
                const uint t = t_sub_start + s;
                const size_t row_idx = (size_t)b * (size_t)T + (size_t)t;
                device const float* qkv_t = qkv_silu + row_idx * (size_t)conv_dim;
                device const float* q_ptr = qkv_t + (size_t)h_k * (size_t)d_k;
                device const float* k_ptr = qkv_t + (size_t)key_dim + (size_t)h_k * (size_t)d_k;

                // Load & L2-normalize Q (with q_scale) & K
                if (lid < 128u) {
                    const float qv = (lid < d_k) ? q_ptr[lid] : 0.0f;
                    const float kv = (lid < d_k) ? k_ptr[lid] : 0.0f;
                    const float rq = simd_sum(qv * qv);
                    const float rk = simd_sum(kv * kv);
                    if (simd_lane == 0u) {
                        tg_sg[simd_id] = rq;
                        tg_sg[4u + simd_id] = rk;
                    }
                    sq[lid] = qv;
                    sk[lid] = kv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (lid < 128u) {
                    const float tot_q = (tg_sg[0] + tg_sg[1]) + (tg_sg[2] + tg_sg[3]);
                    const float tot_k = (tg_sg[4] + tg_sg[5]) + (tg_sg[6] + tg_sg[7]);
                    sq[lid] *= rsqrt(tot_q + params.eps) * params.q_scale;
                    sk[lid] *= rsqrt(tot_k + params.eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const size_t gb_idx = row_idx * (size_t)H_v + (size_t)h_v;
                const float decay = exp(g_in[gb_idx]);
                const float beta = beta_in[gb_idx];
                const float d_o_j = (col < d_v)
                    ? d_o[row_idx * (size_t)val_dim + (size_t)h_v * (size_t)d_v + (size_t)col]
                    : 0.0f;
                const float delta_j = tg_delta[s][col];
                const float diff_j = tg_diff[s][col];
                device const float* s_dec_slot = s_hist_h + (size_t)s * s_mat_elems;

                // D1: dS_new = dS + q_hat * d_o^T; d_delta = dS_new^T k_hat; d_q_hat = S_new * d_o
                // Reuse s_reg[k] to cache s_dec_slot for D2 (zero extra registers).
                float d_delta_part = 0.0f;
                for (uint k = 0u; k < k_end; ++k) {
                    const float q_i = sq[r0 + k];
                    const float k_i = sk[r0 + k];
                    const float s_dec_v = (col < d_v) ? s_dec_slot[(size_t)(r0 + k) * (size_t)d_v + (size_t)col] : 0.0f;
                    s_reg[k] = s_dec_v;
                    const float ds_new_v = (col < d_v) ? fma(q_i, d_o_j, ds_reg[k]) : 0.0f;
                    ds_reg[k] = ds_new_v;
                    d_delta_part = fma(ds_new_v, k_i, d_delta_part);
                    const float s_new_v = fma(k_i, delta_j, s_dec_v);
                    const float dq_sg = simd_sum((col < d_v) ? (s_new_v * d_o_j) : 0.0f);
                    if (simd_lane == 0u) {
                        tg_dq_red[seg][col_sg][k] = dq_sg;
                    }
                }
                tg_col_red[seg][col] = d_delta_part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // D2: d_v, d_pred, d_k_hat, dS_dec, d_g, d_beta, and propagate dS = decay * dS_dec
                const float d_delta_j =
                    (tg_col_red[0][col] + tg_col_red[1][col]) +
                    (tg_col_red[2][col] + tg_col_red[3][col]);
                const float d_v_j = (col < d_v) ? (beta * d_delta_j) : 0.0f;
                const float d_pred_j = -d_v_j;

                if (seg == 0u && col < d_v) {
                    d_qkv_silu[row_idx * (size_t)conv_dim + (size_t)(2u * key_dim + h_v * d_v + col)] = d_v_j;
                }

                float d_g_local = 0.0f;
                for (uint k = 0u; k < k_end; ++k) {
                    const float k_i = sk[r0 + k];
                    const float ds_new_v = ds_reg[k];
                    const float s_dec_v = s_reg[k];
                    const float dk_contrib = (col < d_v) ? fma(ds_new_v, delta_j, s_dec_v * d_pred_j) : 0.0f;
                    const float dk_sg = simd_sum(dk_contrib);
                    if (simd_lane == 0u) {
                        tg_dk_red[seg][col_sg][k] = dk_sg;
                    }
                    const float ds_dec_v = (col < d_v) ? fma(k_i, d_pred_j, ds_new_v) : 0.0f;
                    d_g_local = fma(ds_dec_v, s_dec_v, d_g_local);
                    ds_reg[k] = decay * ds_dec_v;
                }

                const float dg_sg = simd_sum(d_g_local);
                if (simd_lane == 0u) {
                    tg_sg[simd_id] = dg_sg;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Coalesced write of per-head dq_hat_hv and dk_hat_hv
                if (col_sg == 0u && simd_lane < k_end) {
                    const uint i = r0 + simd_lane;
                    const float dq_tot =
                        (tg_dq_red[seg][0][simd_lane] + tg_dq_red[seg][1][simd_lane]) +
                        (tg_dq_red[seg][2][simd_lane] + tg_dq_red[seg][3][simd_lane]);
                    const float dk_tot =
                        (tg_dk_red[seg][0][simd_lane] + tg_dk_red[seg][1][simd_lane]) +
                        (tg_dk_red[seg][2][simd_lane] + tg_dk_red[seg][3][simd_lane]);
                    const size_t qk_off = (row_idx * (size_t)H_v + (size_t)h_v) * (size_t)d_k + (size_t)i;
                    dq_hat_hv[qk_off] = dq_tot;
                    dk_hat_hv[qk_off] = dk_tot;
                }

                if (lid == 0u) {
                    float dg_tot = 0.0f;
                    for (uint s_i = 0u; s_i < 16u; ++s_i) {
                        dg_tot += tg_sg[s_i];
                    }
                    d_g_out[gb_idx] = dg_tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Reduce d_beta across seg 0 (first 4 SGs cover col 0..127)
                if (seg == 0u) {
                    const float db_sg = simd_sum((col < d_v) ? (d_delta_j * diff_j) : 0.0f);
                    if (simd_lane == 0u) {
                        tg_sg[col_sg] = db_sg;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (lid == 0u) {
                    const float db_tot = (tg_sg[0] + tg_sg[1]) + (tg_sg[2] + tg_sg[3]);
                    d_beta_out[gb_idx] = db_tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 33b. GDN DeltaNet Recurrence Backward Pass 2 (Deterministic GQA Reduction +
//      Exact L2-Norm & Q-Scale Jacobian)
//      1 threadgroup (128 threads = 4 SIMD-groups) per (h_k, t, b).
//      Reduces dq_hat_hv / dk_hat_hv across gva_ratio = H_v / H_k value heads,
//      applies exact L2-norm Jacobian, and writes d_q_raw / d_k_raw into d_qkv_silu.
// ---------------------------------------------------------------------------

kernel void gdn_recurrence_bwd_qk_norm_f32(
    device const float* qkv_silu [[buffer(0)]],
    device const float* dq_hat_hv [[buffer(1)]],
    device const float* dk_hat_hv [[buffer(2)]],
    device float* d_qkv_silu [[buffer(3)]],
    constant GdnRecurrenceParams& params [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint h_k = tg_id.x;
    const uint t = tg_id.y;
    const uint b = tg_id.z;
    if (h_k >= params.num_k_heads || t >= params.seq_len || b >= params.num_seqs) {
        return;
    }

    const uint T = params.seq_len;
    const uint H_k = params.num_k_heads;
    const uint H_v = params.num_v_heads;
    const uint d_k = params.key_head_dim;
    const uint d_v = params.val_head_dim;
    const uint key_dim = H_k * d_k;
    const uint val_dim = H_v * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = H_v / H_k;

    const size_t row_idx = (size_t)b * (size_t)T + (size_t)t;
    const size_t qkv_base = row_idx * (size_t)conv_dim;
    device const float* q_ptr = qkv_silu + qkv_base + (size_t)h_k * (size_t)d_k;
    device const float* k_ptr = qkv_silu + qkv_base + (size_t)key_dim + (size_t)h_k * (size_t)d_k;
    device float* dq_out = d_qkv_silu + qkv_base + (size_t)h_k * (size_t)d_k;
    device float* dk_out = d_qkv_silu + qkv_base + (size_t)key_dim + (size_t)h_k * (size_t)d_k;

    threadgroup float tg_red[4][4];

    const bool active = (tid < d_k);
    const float q_val = active ? q_ptr[tid] : 0.0f;
    const float k_val = active ? k_ptr[tid] : 0.0f;

    float dq_h = 0.0f;
    float dk_h = 0.0f;
    if (active) {
        const uint hv_base = h_k * gva_ratio;
        for (uint r = 0u; r < gva_ratio; ++r) {
            const size_t hv_off = (row_idx * (size_t)H_v + (size_t)(hv_base + r)) * (size_t)d_k + (size_t)tid;
            dq_h += dq_hat_hv[hv_off];
            dk_h += dk_hat_hv[hv_off];
        }
    }

    const float sq_q = simd_sum(q_val * q_val);
    const float sq_k = simd_sum(k_val * k_val);
    const float dt_q = simd_sum(dq_h * q_val);
    const float dt_k = simd_sum(dk_h * k_val);
    if (simd_lane == 0u) {
        tg_red[0][simd_id] = sq_q;
        tg_red[1][simd_id] = sq_k;
        tg_red[2][simd_id] = dt_q;
        tg_red[3][simd_id] = dt_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        const float r_q = ((tg_red[0][0] + tg_red[0][1]) + (tg_red[0][2] + tg_red[0][3])) + params.eps;
        const float r_k = ((tg_red[1][0] + tg_red[1][1]) + (tg_red[1][2] + tg_red[1][3])) + params.eps;
        const float dot_q = (tg_red[2][0] + tg_red[2][1]) + (tg_red[2][2] + tg_red[2][3]);
        const float dot_k = (tg_red[3][0] + tg_red[3][1]) + (tg_red[3][2] + tg_red[3][3]);

        const float inv_q = rsqrt(r_q) * params.q_scale;
        const float inv_k = rsqrt(r_k);
        dq_out[tid] = inv_q * (dq_h - (dot_q / r_q) * q_val);
        dk_out[tid] = inv_k * (dk_h - (dot_k / r_k) * k_val);
    }
}

// ---------------------------------------------------------------------------
// 34. GDN Per-Head Gated RMSNorm Forward & Exact Backward
//     y[r, j] = rmsnorm(o[r, :], weight[:], eps)[j] * silu(z[r, j])
//     where r in [0 .. B*T*H_v) and weight has shared shape [d_v].
// ---------------------------------------------------------------------------

kernel void gdn_gated_rmsnorm_fwd_f32(
    device const float* o_in [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* inv_rms_out [[buffer(4)]],
    constant GdnGatedRmsNormParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.total_heads) {
        return;
    }

    threadgroup float sg_partials[32];
    threadgroup float sg_comp[32];

    const size_t row_off = (size_t)tg_id * (size_t)params.head_dim;
    device const float* o_row = o_in + row_off;
    device const float* z_row = z_in + row_off;
    device float* out_row = out + row_off;

    float local_sq = 0.0f;
    float local_c = 0.0f;
    for (uint d = tid; d < params.head_dim; d += tg_size) {
        const float v = o_row[d];
        const float sq = v * v;
        const float sq_err = fma(v, v, -sq);
        const float t = local_sq + sq;
        if (fabs(local_sq) >= fabs(sq)) {
            local_c += ((local_sq - t) + sq) + sq_err;
        } else {
            local_c += ((sq - t) + local_sq) + sq_err;
        }
        local_sq = t;
    }

    const float sg_sum = simd_sum(local_sq);
    const float sg_c = simd_sum(local_c);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
        sg_comp[simd_id] = sg_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float lane_c = (simd_lane < simd_groups) ? sg_comp[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val) + simd_sum(lane_c);
        if (simd_lane == 0u) {
            const float inv_rms = 1.0f / sqrt(total_sq / float(params.head_dim) + params.eps);
            sg_partials[0] = inv_rms;
            inv_rms_out[tg_id] = inv_rms;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint d = tid; d < params.head_dim; d += tg_size) {
        const float zv = z_row[d];
        const float silu_z = zv / (1.0f + exp(-zv));
        out_row[d] = (o_row[d] * inv_rms * weight[d]) * silu_z;
    }
}

kernel void gdn_gated_rmsnorm_bwd_dx_f32(
    device const float* o_in [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* inv_rms_buf [[buffer(3)]],
    device const float* dy [[buffer(4)]],
    device float* d_o [[buffer(5)]],
    device float* d_z [[buffer(6)]],
    constant GdnGatedRmsNormParams& params [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.total_heads) {
        return;
    }

    threadgroup float sg_partials[32];

    const size_t row_off = (size_t)tg_id * (size_t)params.head_dim;
    device const float* o_row = o_in + row_off;
    device const float* z_row = z_in + row_off;
    device const float* dy_row = dy + row_off;
    device float* do_row = d_o + row_off;
    device float* dz_row = d_z + row_off;
    const float inv_rms = inv_rms_buf[tg_id];

    float local_dot = 0.0f;
    for (uint d = tid; d < params.head_dim; d += tg_size) {
        const float zv = z_row[d];
        const float silu_z = zv / (1.0f + exp(-zv));
        const float du = dy_row[d] * silu_z;
        local_dot += (du * weight[d]) * o_row[d];
    }

    const float sg_sum = simd_sum(local_dot);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float dot_ux = simd_sum(lane_val);
        if (simd_lane == 0u) {
            sg_partials[0] = (inv_rms * inv_rms * inv_rms) * dot_ux / float(params.head_dim);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float coeff = sg_partials[0];
    const bool accum = (params.accumulate != 0u);
    for (uint d = tid; d < params.head_dim; d += tg_size) {
        const float ov = o_row[d];
        const float zv = z_row[d];
        const float wv = weight[d];
        const float dyv = dy_row[d];
        const float sig = 1.0f / (1.0f + exp(-zv));
        const float silu_z = zv * sig;
        const float dsilu_z = sig * (1.0f + zv * (1.0f - sig));

        const float du = dyv * silu_z;
        const float do_val = inv_rms * (du * wv) - coeff * ov;
        const float u_norm = ov * inv_rms * wv;
        const float dz_val = dyv * u_norm * dsilu_z;

        do_row[d] = accum ? (do_row[d] + do_val) : do_val;
        dz_row[d] = accum ? (dz_row[d] + dz_val) : dz_val;
    }
}

kernel void gdn_gated_rmsnorm_bwd_dw_f32(
    device const float* o_in [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* inv_rms_buf [[buffer(2)]],
    device const float* dy [[buffer(3)]],
    device float* dw [[buffer(4)]],
    constant GdnGatedRmsNormParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[4][32];

    const uint d = tg_id * 32u + simd_lane;
    float acc = 0.0f;
    if (d < params.head_dim) {
        for (uint r = simd_id; r < params.total_heads; r += 4u) {
            const size_t idx = (size_t)r * (size_t)params.head_dim + (size_t)d;
            const float zv = z_in[idx];
            const float silu_z = zv / (1.0f + exp(-zv));
            acc += (dy[idx] * silu_z) * o_in[idx] * inv_rms_buf[r];
        }
    }
    partial[simd_id][simd_lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && d < params.head_dim) {
        const float total =
            (partial[0][simd_lane] + partial[1][simd_lane]) +
            (partial[2][simd_lane] + partial[3][simd_lane]);
        dw[d] = (params.accumulate != 0u) ? (dw[d] + total) : total;
    }
}

// ---------------------------------------------------------------------------
// 35. Full-Attention Split Q/Gate, Merge dQ/dGate, and Sigmoid Output Gate
// ---------------------------------------------------------------------------

kernel void split_q_gate_f32(
    device const float* q_proj_out [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* gate_out [[buffer(2)]],
    constant SplitQGateTrainParams& params [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint h = gid.y;
    const uint r = gid.z;
    if (d >= params.head_dim || h >= params.n_heads || r >= params.rows) {
        return;
    }
    const size_t rh = (size_t)r * (size_t)params.n_heads + (size_t)h;
    const size_t src_base = rh * (size_t)(2u * params.head_dim);
    const size_t dst_base = rh * (size_t)params.head_dim;
    q_out[dst_base + (size_t)d] = q_proj_out[src_base + (size_t)d];
    gate_out[dst_base + (size_t)d] = q_proj_out[src_base + (size_t)params.head_dim + (size_t)d];
}

kernel void merge_dq_dgate_f32(
    device const float* dq [[buffer(0)]],
    device const float* dgate [[buffer(1)]],
    device float* d_q_proj_out [[buffer(2)]],
    constant SplitQGateTrainParams& params [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint h = gid.y;
    const uint r = gid.z;
    if (d >= params.head_dim || h >= params.n_heads || r >= params.rows) {
        return;
    }
    const size_t rh = (size_t)r * (size_t)params.n_heads + (size_t)h;
    const size_t src_base = rh * (size_t)params.head_dim;
    const size_t dst_base = rh * (size_t)(2u * params.head_dim);
    d_q_proj_out[dst_base + (size_t)d] = dq[src_base + (size_t)d];
    d_q_proj_out[dst_base + (size_t)params.head_dim + (size_t)d] = dgate[src_base + (size_t)d];
}

kernel void attn_output_gate_fwd_f32(
    device const float* ctx [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant TrainElemParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        const float sig = 1.0f / (1.0f + exp(-gate[gid]));
        out[gid] = ctx[gid] * sig;
    }
}

kernel void attn_output_gate_bwd_f32(
    device const float* d_out [[buffer(0)]],
    device const float* ctx [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device float* d_ctx [[buffer(3)]],
    device float* d_gate [[buffer(4)]],
    constant TrainElemParams& params [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        const float sig = 1.0f / (1.0f + exp(-gate[gid]));
        const float dout = d_out[gid];
        d_ctx[gid] = dout * sig;
        d_gate[gid] = dout * ctx[gid] * sig * (1.0f - sig);
    }
}

// ---------------------------------------------------------------------------
// 36. Batched Partial Half-Split RoPE (Standard, SWA, and Recall-Block)
//     Rotates ONLY [0..rotary_dim) inside [0..head_dim) with frequency denominator
//     rotary_dim (matching Qwen3.8 / gdn_cpu.zig). Channels [rotary_dim..head_dim)
//     are untouched identity in both forward (dir=+1.0f) and backward (dir=-1.0f).
// ---------------------------------------------------------------------------

kernel void batched_partial_rope_f32(
    device float* data [[buffer(0)]],
    constant BatchedPartialRopeParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_rot = params.rotary_dim >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint row_idx = gid.z;
    const uint total_rows = params.num_seqs * params.seq_len;

    if (pair_idx >= half_rot || head_idx >= params.n_heads || row_idx >= total_rows) {
        return;
    }

    const uint s = row_idx % params.seq_len;
    const float pos = float(params.pos_offset + s);
    const float exponent = float(2u * pair_idx) / float(params.rotary_dim);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle) * params.dir;

    const size_t base = ((size_t)row_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_rot];

    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_rot] = x0 * sin_a + x1 * cos_a;
}

kernel void batched_swa_partial_rope_f32(
    device float* data [[buffer(0)]],
    constant BatchedSwaPartialRopeParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_rot = params.rotary_dim >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint flat_row = gid.z;
    const uint pref_rows = params.num_chunks * params.prefix_len;
    const uint seq_rows = pref_rows + params.num_tokens;
    const uint total_rows = params.num_seqs * seq_rows;

    if (pair_idx >= half_rot || head_idx >= params.n_heads || flat_row >= total_rows) {
        return;
    }

    const uint row_in_seq = flat_row % seq_rows;
    float pos;
    if (row_in_seq < pref_rows) {
        const uint k = row_in_seq / params.prefix_len;
        const uint r = row_in_seq % params.prefix_len;
        pos = float(k * params.chunk_size + r);
    } else {
        const uint p = row_in_seq - pref_rows;
        pos = float(p + params.prefix_len);
    }

    const float exponent = float(2u * pair_idx) / float(params.rotary_dim);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle) * params.dir;

    const size_t base = ((size_t)flat_row * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_rot];
    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_rot] = x0 * sin_a + x1 * cos_a;
}

kernel void batched_recall_block_partial_rope_f32(
    device float* data [[buffer(0)]],
    constant BatchedRecallPartialRopeParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_rot = params.rotary_dim >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint flat_row = gid.z;
    const uint total_rows = params.num_seqs * params.num_blocks * params.block_len;
    if (pair_idx >= half_rot || head_idx >= params.n_heads || flat_row >= total_rows) {
        return;
    }

    const uint blk_rows = params.num_blocks * params.block_len;
    const uint row_in_seq = flat_row % blk_rows;
    const uint m = row_in_seq / params.block_len;
    const uint b = row_in_seq % params.block_len;
    const float pos = float(m * params.block_stride + b + params.rope_base);

    const float exponent = float(2u * pair_idx) / float(params.rotary_dim);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle) * params.dir;

    const size_t base = ((size_t)flat_row * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_rot];
    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_rot] = x0 * sin_a + x1 * cos_a;
}

