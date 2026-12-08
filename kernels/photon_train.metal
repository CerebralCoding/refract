#include <metal_stdlib>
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

    for (uint k_base = 0u; k_base < params.k; k_base += 32u) {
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
    }

    simdgroup_store(acc00, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc01, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32);
    simdgroup_store(acc10, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc11, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = tid & 31u;
    const uint out_row_base = tid >> 5;
    const uint gn = block_n + out_col;
    if (gn < params.n) {
        const float b_val = ((params.flags & 1u) != 0u) ? bias[gn] : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = out_row_base + i * 4u;
            const uint gm = block_m + r;
            if (gm < params.m) {
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = tile_c[r * 32u + out_col] + b_val;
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

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* x_row = x + row_off;
    device float* out_row = out + row_off;

    float local_sq = 0.0f;
    for (uint d = tid; d < params.dim; d += tg_size) {
        float v = x_row[d];
        local_sq += v * v;
    }

    float sg_sum = simd_sum(local_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            float inv_rms = 1.0f / sqrt(total_sq / float(params.dim) + params.eps);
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
