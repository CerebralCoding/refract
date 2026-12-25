#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define VISION_HAS_MPP_NAX 1
#else
#define VISION_HAS_MPP_NAX 0
#endif
using namespace metal;

// ---------------------------------------------------------------------------
// Parameter blocks (explicit 4/8-byte aligned ABI matching src/metal/vision_kernels.zig)
// ---------------------------------------------------------------------------

struct PatchEmbedParams {
    uint h;
    uint w;
    uint patch_size;
    uint d_v;
    uint h_p;
    uint w_p;
    uint base_grid;
    uint num_tiles;
};

struct VitLayerNormParams {
    uint rows;
    uint dim;
    float eps;
    uint _pad;
};

struct VitElementwiseParams {
    uint count;
    uint _pad;
};

struct VitBiSdpaParams {
    uint num_tiles;
    uint n_tokens;
    uint n_heads;
    uint head_dim;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct PixelShuffleParams {
    uint num_tiles;
    uint h_p;
    uint w_p;
    uint d_v;
    uint merge_size;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// ---------------------------------------------------------------------------
// 1. 2D Patch Embedding (Conv2d stride=patch_size) + bias + learned 2D pos_embed
//    Input images: [num_tiles, 3, H, W] planar FP32
//    Weight: [D_v, 3, P, P], Bias: [D_v], PosEmbed: [base_grid*base_grid, D_v]
//    Output: [num_tiles * H_p * W_p, D_v]
// ---------------------------------------------------------------------------

kernel void patch_embed_2d_f32(
    device const float* images [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* pos_embed [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant PatchEmbedParams& params [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint global_patch = gid.y;
    const uint patches_per_tile = params.h_p * params.w_p;
    const uint total_patches = params.num_tiles * patches_per_tile;
    if (d >= params.d_v || global_patch >= total_patches) {
        return;
    }

    const uint tile = global_patch / patches_per_tile;
    const uint local_p = global_patch % patches_per_tile;
    const uint py = local_p / params.w_p;
    const uint px = local_p % params.w_p;

    const size_t plane = (size_t)params.h * (size_t)params.w;
    const size_t tile_base = (size_t)tile * 3u * plane;
    const size_t k_c_stride = (size_t)params.patch_size * (size_t)params.patch_size;
    const size_t w_d_base = (size_t)d * 3u * k_c_stride;

    float acc = bias[d];
    for (uint c = 0u; c < 3u; ++c) {
        const size_t img_c_base = tile_base + (size_t)c * plane;
        const size_t w_c_base = w_d_base + (size_t)c * k_c_stride;
        for (uint ky = 0u; ky < params.patch_size; ++ky) {
            const size_t iy = (size_t)py * (size_t)params.patch_size + (size_t)ky;
            const size_t img_row = img_c_base + iy * (size_t)params.w + (size_t)px * (size_t)params.patch_size;
            const size_t w_row = w_c_base + (size_t)ky * (size_t)params.patch_size;
            for (uint kx = 0u; kx < params.patch_size; ++kx) {
                acc += images[img_row + (size_t)kx] * weight[w_row + (size_t)kx];
            }
        }
    }

    // Add learned 2D positional embedding (exact match or align_corners=false bilinear interpolation)
    if (params.h_p == params.base_grid && params.w_p == params.base_grid) {
        acc += pos_embed[(size_t)local_p * (size_t)params.d_v + (size_t)d];
    } else {
        const float bg_f = float(params.base_grid);
        const float max_coord = float(params.base_grid - 1u);
        const float sy = clamp((float(py) + 0.5f) * (bg_f / float(params.h_p)) - 0.5f, 0.0f, max_coord);
        const float sx = clamp((float(px) + 0.5f) * (bg_f / float(params.w_p)) - 0.5f, 0.0f, max_coord);
        const uint y0 = uint(floor(sy));
        const uint x0 = uint(floor(sx));
        const uint y1 = min(y0 + 1u, params.base_grid - 1u);
        const uint x1 = min(x0 + 1u, params.base_grid - 1u);
        const float wy = sy - float(y0);
        const float wx = sx - float(x0);
        const float wy0 = 1.0f - wy;
        const float wx0 = 1.0f - wx;

        const float p00 = pos_embed[((size_t)y0 * (size_t)params.base_grid + (size_t)x0) * (size_t)params.d_v + (size_t)d];
        const float p01 = pos_embed[((size_t)y0 * (size_t)params.base_grid + (size_t)x1) * (size_t)params.d_v + (size_t)d];
        const float p10 = pos_embed[((size_t)y1 * (size_t)params.base_grid + (size_t)x0) * (size_t)params.d_v + (size_t)d];
        const float p11 = pos_embed[((size_t)y1 * (size_t)params.base_grid + (size_t)x1) * (size_t)params.d_v + (size_t)d];
        const float top = p00 * wx0 + p01 * wx;
        const float bot = p10 * wx0 + p11 * wx;
        acc += top * wy0 + bot * wy;
    }

    out[(size_t)global_patch * (size_t)params.d_v + (size_t)d] = acc;
}

// ---------------------------------------------------------------------------
// 2. Full LayerNorm (mean + variance + eps + affine weight & bias)
//    1 threadgroup per row, SIMD-group + threadgroup reduction in strict FP32
// ---------------------------------------------------------------------------

kernel void vit_layernorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VitLayerNormParams& params [[buffer(4)]],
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
    threadgroup float tg_stats[2];

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* x_row = x + row_off;
    device float* out_row = out + row_off;

    // Cache x_row in registers when dim <= tg_size * 16 (avoids 3x global-memory reads).
    constexpr uint MAX_REG = 16u;
    const bool use_cache = (params.dim <= tg_size * MAX_REG);
    float x_cache[MAX_REG];

    // Pass 1: mean
    float local_sum = 0.0f;
    if (use_cache) {
        uint idx = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++idx) {
            const float xv = x_row[d];
            x_cache[idx] = xv;
            local_sum += xv;
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            local_sum += x_row[d];
        }
    }
    float sg_sum = simd_sum(local_sum);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        float total_sum = simd_sum(lane_val);
        if (simd_lane == 0u) {
            tg_stats[0] = total_sum / float(params.dim);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_stats[0];

    // Pass 2: variance (from register cache when available)
    float local_var = 0.0f;
    if (use_cache) {
        uint idx = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++idx) {
            float diff = x_cache[idx] - mean;
            local_var += diff * diff;
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            float diff = x_row[d] - mean;
            local_var += diff * diff;
        }
    }
    float sg_var = simd_sum(local_var);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_var;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        float total_var = simd_sum(lane_val);
        if (simd_lane == 0u) {
            float variance = total_var / float(params.dim);
            tg_stats[1] = 1.0f / sqrt(variance + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = tg_stats[1];

    // Pass 3: affine normalize (from register cache when available)
    if (use_cache) {
        uint idx = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++idx) {
            out_row[d] = (x_cache[idx] - mean) * inv_std * weight[d] + bias[d];
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            out_row[d] = (x_row[d] - mean) * inv_std * weight[d] + bias[d];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Exact PyTorch tanh-approx GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//    Supports in-place (in == out) and out-of-place execution.
// ---------------------------------------------------------------------------

kernel void gelu_tanh_f32(
    device const float* input [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant VitElementwiseParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.count) {
        return;
    }
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float GELU_COEFF = 0.044715f;
    const float x = input[gid];
    const float inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
    out[gid] = 0.5f * x * (1.0f + tanh(inner));
}

// ---------------------------------------------------------------------------
// 4. High-Occupancy Tiled Flash-SDPA (Full Bidirectional / Non-Causal, FP32)
//    Inputs Q, K, V, Out: [num_tiles, n_tokens, n_heads, head_dim]
//    Strictly block-diagonal across tiles; full [0..n_tokens) attention per tile.
//    - head_dim <= 64:  B_r=32, B_c=32 simdgroup_float8x8 FlashAttention-2
//                       (4 SIMD-groups = 128 threads, coalesced float4 loads,
//                       32-lane hardware simd_max/simd_sum online softmax, 20.25 KiB TG)
//    - 64 < head_dim <= 256: B_r=8, B_c=16 threadgroup-cached tiled online softmax
//                       (4 SIMD-groups = 128 threads, 2 queries/SIMD-group, 16 KiB TG)
//    - head_dim > 256:  General exact fallback (1 query per threadgroup)
// ---------------------------------------------------------------------------

inline void load_tile_32x80_f32(
    device const float* src_base,
    size_t d_v,
    uint base_tok,
    uint n_tokens,
    uint head_dim,
    uint num_d8,
    uint tid,
    threadgroup float* dst_tg,
    uint tg_stride
) {
    const uint cols4 = num_d8 * 2u;
    const uint total_v4 = 32u * cols4;
    for (uint idx = tid; idx < total_v4; idx += 128u) {
        const uint r = idx / cols4;
        const uint c4 = idx - r * cols4;
        const uint col = c4 << 2;
        const uint tok = base_tok + r;
        threadgroup float* dst_row = dst_tg + r * tg_stride + col;
        if (tok < n_tokens) {
            device const float* src_row = src_base + (size_t)tok * d_v;
            if (col + 3u < head_dim) {
                const float4 v4 = float4(*(device const packed_float4*)(src_row + col));
                dst_row[0] = v4.x;
                dst_row[1] = v4.y;
                dst_row[2] = v4.z;
                dst_row[3] = v4.w;
            } else {
                for (uint e = 0u; e < 4u; ++e) {
                    const uint d = col + e;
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

kernel void vit_bidirectional_sdpa_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VitBiSdpaParams& params [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // Shared 16.0 KiB threadgroup scratch pool (fits <=16 KiB for 2 TGs/core occupancy on Apple Silicon).
    threadgroup float tg_mem[4096];

    const uint head = tg_id.x;
    const uint tile = tg_id.z;
    if (head >= params.n_heads || tile >= params.num_tiles) {
        return;
    }

    const size_t d_v = (size_t)params.n_heads * (size_t)params.head_dim;
    const size_t tile_base = (size_t)tile * (size_t)params.n_tokens * d_v;
    const size_t head_off = (size_t)head * (size_t)params.head_dim;
    device const float* q_head = q + tile_base + head_off;
    device const float* k_head = k + tile_base + head_off;
    device const float* v_head = v + tile_base + head_off;
    device float* out_head = out + tile_base + head_off;

    // -----------------------------------------------------------------------
    // Fast Path A: head_dim <= 80 (covers 64 and Qwen3.8/Qwen4 72)
    //              B_r=32, B_c=32 simdgroup_float8x8 FlashAttention (15.0 KiB TG SRAM)
    //              Keeps o_acc[10] + row_max[8] + row_sum[8] in registers; reuses tg_kv for rare rescale & writeback.
    // -----------------------------------------------------------------------
    if (params.head_dim <= 80u) {
        const uint q_block = tg_id.y * 32u;
        if (q_block >= params.n_tokens) {
            return;
        }

        constexpr uint KV_STRIDE = 84u;
        constexpr uint S_STRIDE = 36u;
        constexpr float LOG2E = 1.4426950408889634f;
        const float scale_log2e = params.scale * LOG2E;
        const uint num_d8 = (params.head_dim + 7u) >> 3;

        threadgroup float* tg_kv = tg_mem;       // [32, 84] = 2688 floats (10.5 KiB)
        threadgroup float* tg_s = tg_mem + 2688; // [32, 36] = 1152 floats (4.5 KiB) -> 15.0 KiB total

        // 1. Load Q[q_block..q_block+32, 0..head_dim] into tg_kv, then into SIMD registers.
        load_tile_32x80_f32(q_head, d_v, q_block, params.n_tokens, params.head_dim, num_d8, tid, tg_kv, KV_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_mat[10];
        simdgroup_float8x8 o_acc[10];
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

        // 2. Main FlashAttention loop over K/V tiles of size B_c = 32.
        for (uint k_block = 0u; k_block < params.n_tokens; k_block += 32u) {
            const uint k_valid = min(32u, params.n_tokens - k_block);

            // 2a. Cooperative coalesced float4 load of K tile [32, <=80].
            load_tile_32x80_f32(k_head, d_v, k_block, params.n_tokens, params.head_dim, num_d8, tid, tg_kv, KV_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2b. S_sg[8, 32] = Q_sg[8, hd] @ K_tile[32, hd]^T via simdgroup_float8x8.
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

            // 2c. 32-lane hardware online softmax on tg_s -> P + lazy register o_acc rescale via tg_kv.
            const uint col = simd_lane;
            const bool k_in = (col < k_valid);
            float rescale_row[8];
            bool any_rescale = false;
            for (uint i = 0u; i < 8u; ++i) {
                const uint r = simd_id * 8u + i;
                const float s_val = k_in ? (tg_s[r * S_STRIDE + col] * scale_log2e) : -FLT_MAX;
                const float tile_max = simd_max(s_val);
                const float old_max = row_max[i];
                const float new_max = (k_block == 0u) ? tile_max : max(old_max, tile_max);
                const float p_val = k_in ? exp2(s_val - new_max) : 0.0f;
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
                        o_row[col] *= rs;
                        if (col + 32u < params.head_dim) o_row[col + 32u] *= rs;
                        if (col + 64u < params.head_dim) o_row[col + 64u] *= rs;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint c = 0u; c < num_d8; ++c) {
                    simdgroup_load(o_acc[c], kv_sg_ptr + c * 8u, KV_STRIDE);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2d. Cooperative coalesced float4 load of V tile [32, <=80] into tg_kv.
            load_tile_32x80_f32(v_head, d_v, k_block, params.n_tokens, params.head_dim, num_d8, tid, tg_kv, KV_STRIDE);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2e. O_sg[8, hd] += P_sg[8, 32] @ V_tile[32, hd] directly in registers!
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

        // 3. Final row normalization and coalesced writeback via tg_kv.
        for (uint c = 0u; c < num_d8; ++c) {
            simdgroup_store(o_acc[c], kv_sg_ptr + c * 8u, KV_STRIDE);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = simd_lane;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = simd_id * 8u + i;
            const uint q_idx = q_block + r;
            if (q_idx < params.n_tokens) {
                const float inv_sum = (row_sum[i] > 0.0f) ? (1.0f / row_sum[i]) : 0.0f;
                device float* dst_row = out_head + (size_t)q_idx * d_v;
                threadgroup const float* o_row = kv_sg_ptr + i * KV_STRIDE;
                if (col < params.head_dim) {
                    dst_row[col] = o_row[col] * inv_sum;
                }
                if (col + 32u < params.head_dim) {
                    dst_row[col + 32u] = o_row[col + 32u] * inv_sum;
                }
                if (col + 64u < params.head_dim) {
                    dst_row[col + 64u] = o_row[col + 64u] * inv_sum;
                }
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Fast Path B: 64 < head_dim <= 256 — B_r=8 (2 Q/SIMD-group), B_c=16 TG-cached FlashAttention
    // -----------------------------------------------------------------------
    if (params.head_dim <= 256u) {
        const uint q_block = tg_id.y * 8u;
        if (q_block >= params.n_tokens) {
            return;
        }

        threadgroup float* tg_kv = tg_mem; // [16, head_dim] <= 4096 floats (16 KiB)
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        const uint q_idx0 = q_block + simd_id * 2u;
        const uint q_idx1 = q_idx0 + 1u;
        const bool has_q0 = (q_idx0 < params.n_tokens);
        const bool has_q1 = (q_idx1 < params.n_tokens);

        float q_reg0[8];
        float q_reg1[8];
        float acc0[8];
        float acc1[8];
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg0[c] = (has_q0 && d < params.head_dim) ? q_head[(size_t)q_idx0 * d_v + (size_t)d] : 0.0f;
            q_reg1[c] = (has_q1 && d < params.head_dim) ? q_head[(size_t)q_idx1 * d_v + (size_t)d] : 0.0f;
            acc0[c] = 0.0f;
            acc1[c] = 0.0f;
        }

        float max0 = -FLT_MAX;
        float sum0 = 0.0f;
        float max1 = -FLT_MAX;
        float sum1 = 0.0f;

        for (uint k_block = 0u; k_block < params.n_tokens; k_block += 16u) {
            const uint k_valid = min(16u, params.n_tokens - k_block);

            // Cooperative coalesced load of K tile [k_valid, head_dim]
            for (uint kr = simd_id; kr < k_valid; kr += 4u) {
                device const float* src_k = k_head + (size_t)(k_block + kr) * d_v;
                threadgroup float* dst_k = tg_kv + kr * params.head_dim;
                for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                    dst_k[d] = src_k[d];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s0[16];
            float s1[16];
            for (uint j = 0u; j < k_valid; ++j) {
                threadgroup const float* k_row = tg_kv + j * params.head_dim;
                float dot0 = 0.0f;
                float dot1 = 0.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        const float kv = k_row[d];
                        dot0 += q_reg0[c] * kv;
                        dot1 += q_reg1[c] * kv;
                    }
                }
                s0[j] = simd_sum(dot0) * params.scale;
                s1[j] = simd_sum(dot1) * params.scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Cooperative coalesced load of V tile [k_valid, head_dim]
            for (uint vr = simd_id; vr < k_valid; vr += 4u) {
                device const float* src_v = v_head + (size_t)(k_block + vr) * d_v;
                threadgroup float* dst_v = tg_kv + vr * params.head_dim;
                for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                    dst_v[d] = src_v[d];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_q0) {
                float tile_max0 = s0[0];
                for (uint j = 1u; j < k_valid; ++j) {
                    tile_max0 = max(tile_max0, s0[j]);
                }
                const float new_max0 = (k_block == 0u) ? tile_max0 : max(max0, tile_max0);
                const float rescale0 = (k_block == 0u) ? 0.0f : exp(max0 - new_max0);
                if (k_block > 0u) {
                    for (uint c = 0u; c < num_chunks; ++c) {
                        acc0[c] *= rescale0;
                    }
                }
                float tile_sum0 = 0.0f;
                for (uint j = 0u; j < k_valid; ++j) {
                    const float w0 = exp(s0[j] - new_max0);
                    tile_sum0 += w0;
                    threadgroup const float* v_row = tg_kv + j * params.head_dim;
                    for (uint c = 0u; c < num_chunks; ++c) {
                        const uint d = c * 32u + simd_lane;
                        if (d < params.head_dim) {
                            acc0[c] += w0 * v_row[d];
                        }
                    }
                }
                sum0 = sum0 * rescale0 + tile_sum0;
                max0 = new_max0;
            }

            if (has_q1) {
                float tile_max1 = s1[0];
                for (uint j = 1u; j < k_valid; ++j) {
                    tile_max1 = max(tile_max1, s1[j]);
                }
                const float new_max1 = (k_block == 0u) ? tile_max1 : max(max1, tile_max1);
                const float rescale1 = (k_block == 0u) ? 0.0f : exp(max1 - new_max1);
                if (k_block > 0u) {
                    for (uint c = 0u; c < num_chunks; ++c) {
                        acc1[c] *= rescale1;
                    }
                }
                float tile_sum1 = 0.0f;
                for (uint j = 0u; j < k_valid; ++j) {
                    const float w1 = exp(s1[j] - new_max1);
                    tile_sum1 += w1;
                    threadgroup const float* v_row = tg_kv + j * params.head_dim;
                    for (uint c = 0u; c < num_chunks; ++c) {
                        const uint d = c * 32u + simd_lane;
                        if (d < params.head_dim) {
                            acc1[c] += w1 * v_row[d];
                        }
                    }
                }
                sum1 = sum1 * rescale1 + tile_sum1;
                max1 = new_max1;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (has_q0) {
            const float inv_sum0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
            device float* dst0 = out_head + (size_t)q_idx0 * d_v;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    dst0[d] = acc0[c] * inv_sum0;
                }
            }
        }
        if (has_q1) {
            const float inv_sum1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
            device float* dst1 = out_head + (size_t)q_idx1 * d_v;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    dst1[d] = acc1[c] * inv_sum1;
                }
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // General fallback for head_dim > 256 (1 query per threadgroup)
    // -----------------------------------------------------------------------
    const uint q_idx = tg_id.y;
    if (q_idx >= params.n_tokens) {
        return;
    }
    const size_t q_base = tile_base + (size_t)q_idx * d_v + head_off;
    threadgroup float* tg_max = tg_mem;
    threadgroup float* tg_sum = tg_mem + 4;

    float max_score = -FLT_MAX;
    for (uint k_pos = 0u; k_pos < params.n_tokens; ++k_pos) {
        const size_t kv_base = tile_base + (size_t)k_pos * d_v + head_off;
        float dot = 0.0f;
        for (uint d = tid; d < params.head_dim; d += tg_size.x) {
            dot += q[q_base + (size_t)d] * k[kv_base + (size_t)d];
        }
        float sg_dot = simd_sum(dot);
        if (simd_lane == 0u) tg_max[simd_id] = sg_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = (tg_max[0] + tg_max[1]) + (tg_max[2] + tg_max[3]);
            tg_sum[0] = total * params.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        max_score = max(max_score, tg_sum[0]);
    }

    for (uint d = tid; d < params.head_dim; d += tg_size.x) {
        out[q_base + (size_t)d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_exp = 0.0f;
    for (uint k_pos = 0u; k_pos < params.n_tokens; ++k_pos) {
        const size_t kv_base = tile_base + (size_t)k_pos * d_v + head_off;
        float dot = 0.0f;
        for (uint d = tid; d < params.head_dim; d += tg_size.x) {
            dot += q[q_base + (size_t)d] * k[kv_base + (size_t)d];
        }
        float sg_dot = simd_sum(dot);
        if (simd_lane == 0u) tg_max[simd_id] = sg_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = (tg_max[0] + tg_max[1]) + (tg_max[2] + tg_max[3]);
            tg_sum[0] = exp(total * params.scale - max_score);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float w = tg_sum[0];
        sum_exp += w;
        for (uint d = tid; d < params.head_dim; d += tg_size.x) {
            out[q_base + (size_t)d] += w * v[kv_base + (size_t)d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint d = tid; d < params.head_dim; d += tg_size.x) {
        out[q_base + (size_t)d] *= inv_sum;
    }
}

// ---------------------------------------------------------------------------
// 5. Spatial s x s Pixel-Shuffle Merger (Idefics3 / SmolVLM order: (sh, sw, d))
//    Input:  [num_tiles, H_p, W_p, D_v]
//    Output: [num_tiles, (H_p/s)*(W_p/s), s*s*D_v]
// ---------------------------------------------------------------------------

kernel void pixel_shuffle_merge_f32(
    device const float* tokens [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant PixelShuffleParams& params [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint sub = gid.y;
    const uint global_m = gid.z;

    const uint s = params.merge_size;
    const uint s2 = s * s;
    const uint h_m = params.h_p / s;
    const uint w_m = params.w_p / s;
    const uint n_v = h_m * w_m;
    const uint total_m = params.num_tiles * n_v;

    if (d >= params.d_v || sub >= s2 || global_m >= total_m) {
        return;
    }

    const uint tile = global_m / n_v;
    const uint local_m = global_m % n_v;
    const uint my = local_m / w_m;
    const uint mx = local_m % w_m;
    const uint sh = sub / s;
    const uint sw = sub % s;
    const uint py = my * s + sh;
    const uint px = mx * s + sw;

    const size_t src_tok = (size_t)tile * (size_t)(params.h_p * params.w_p) + (size_t)py * (size_t)params.w_p + (size_t)px;
    const size_t dst_dim = (size_t)s2 * (size_t)params.d_v;
    const size_t dst_off = (size_t)global_m * dst_dim + (size_t)sub * (size_t)params.d_v + (size_t)d;
    out[dst_off] = tokens[src_tok * (size_t)params.d_v + (size_t)d];
}

// ===========================================================================
// 6. Qwen3.5 / Qwen3.8 Native Vision Tower Kernels (head_dim = 64 & 72+)
//    Reuses vit_layernorm_f32, gelu_tanh_f32, vit_bidirectional_sdpa_f32 above
//    plus PhotonKernelLib matmul_f32/residual_add_f32.
// ===========================================================================

struct Qwen38PosEmbedParams {
    uint num_patches;
    uint d_vis;
    uint grid_h;
    uint grid_w;
    uint grid_per_side;
    uint merge_size;
    uint _pad0;
    uint _pad1;
};

struct Qwen38VitRope2dParams {
    uint num_patches;
    uint n_heads;
    uint head_dim;
    uint grid_w;
    uint merge_size;
    float rope_theta;
    uint _pad0;
    uint _pad1;
};

struct Qwen38VitLinearParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
};

inline void decode_qwen38_patch_rc(
    uint tok,
    uint grid_w,
    uint merge_size,
    thread uint& r,
    thread uint& c
) {
    const uint s2 = merge_size * merge_size;
    const uint w_m = grid_w / merge_size;
    const uint blk = tok / s2;
    const uint sub = tok % s2;
    const uint br = blk / w_m;
    const uint bc = blk % w_m;
    const uint mr = sub / merge_size;
    const uint mc = sub % merge_size;
    r = br * merge_size + mr;
    c = bc * merge_size + mc;
}

// ---------------------------------------------------------------------------
// 6a. Qwen3.5/3.8 Dynamic Bilinear 2D Position Embedding Add (align_corners=true)
//     Adds interpolated pos_embed[grid_per_side^2, d_vis] in-place to hidden[N, d_vis]
//     where tokens are ordered in 2x2 spatial-merge block order (br, bc, mr, mc).
// ---------------------------------------------------------------------------

kernel void qwen38_vit_add_pos_embed_f32(
    device float* hidden [[buffer(0)]],
    device const float* pos_embed [[buffer(1)]],
    constant Qwen38PosEmbedParams& params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint tok = gid.y;
    if (d >= params.d_vis || tok >= params.num_patches) {
        return;
    }

    uint r = 0u;
    uint c = 0u;
    decode_qwen38_patch_rc(tok, params.grid_w, params.merge_size, r, c);

    const float max_coord = float(params.grid_per_side - 1u);
    const float h_idx = (params.grid_h > 1u) ? (float(r) * max_coord / float(params.grid_h - 1u)) : 0.0f;
    const float w_idx = (params.grid_w > 1u) ? (float(c) * max_coord / float(params.grid_w - 1u)) : 0.0f;
    const uint h0 = uint(floor(h_idx));
    const uint w0 = uint(floor(w_idx));
    const uint h1 = min(h0 + 1u, params.grid_per_side - 1u);
    const uint w1 = min(w0 + 1u, params.grid_per_side - 1u);
    const float dh = h_idx - float(h0);
    const float dw = w_idx - float(w0);
    const float w00 = (1.0f - dh) * (1.0f - dw);
    const float w01 = (1.0f - dh) * dw;
    const float w10 = dh * (1.0f - dw);
    const float w11 = dh * dw;

    const size_t stride = (size_t)params.d_vis;
    const size_t side = (size_t)params.grid_per_side;
    const float p00 = pos_embed[((size_t)h0 * side + (size_t)w0) * stride + (size_t)d];
    const float p01 = pos_embed[((size_t)h0 * side + (size_t)w1) * stride + (size_t)d];
    const float p10 = pos_embed[((size_t)h1 * side + (size_t)w0) * stride + (size_t)d];
    const float p11 = pos_embed[((size_t)h1 * side + (size_t)w1) * stride + (size_t)d];

    hidden[(size_t)tok * stride + (size_t)d] += w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11;
}

// ---------------------------------------------------------------------------
// 6b. Qwen3.5/3.8 2D Vision RoPE (in-place on [num_patches, n_heads, head_dim])
//     Supports head_dim = 64 (0.8B), head_dim = 72 (27B), and any head_dim % 4 == 0.
//     angles[0..freq_dim) = r * inv_freq[k], angles[freq_dim..half_hd) = c * inv_freq[k].
// ---------------------------------------------------------------------------

kernel void qwen38_vit_rope_2d_f32(
    device float* data [[buffer(0)]],
    constant Qwen38VitRope2dParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_hd = params.head_dim >> 1;
    const uint freq_dim = half_hd >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint tok_idx = gid.z;
    if (pair_idx >= half_hd || head_idx >= params.n_heads || tok_idx >= params.num_patches) {
        return;
    }

    uint r = 0u;
    uint c = 0u;
    decode_qwen38_patch_rc(tok_idx, params.grid_w, params.merge_size, r, c);

    const bool is_col = (pair_idx >= freq_dim);
    const uint k = is_col ? (pair_idx - freq_dim) : pair_idx;
    const float pos = is_col ? float(c) : float(r);
    const float inv_freq = 1.0f / pow(params.rope_theta, float(2u * k) / float(half_hd));
    const float angle = pos * inv_freq;
    const float ca = cos(angle);
    const float sa = sin(angle);

    const size_t base = ((size_t)tok_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_hd];
    data[base + pair_idx] = x0 * ca - x1 * sa;
    data[base + pair_idx + half_hd] = x0 * sa + x1 * ca;
}

// ---------------------------------------------------------------------------
// 6c. Fused QKV unpack [N, 3, H, hd] -> Q, K, V [N, H, hd] + 2D Vision RoPE on Q & K
// ---------------------------------------------------------------------------

kernel void qwen38_vit_split_qkv_rope_2d_f32(
    device const float* qkv [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* k_out [[buffer(2)]],
    device float* v_out [[buffer(3)]],
    constant Qwen38VitRope2dParams& params [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_hd = params.head_dim >> 1;
    const uint freq_dim = half_hd >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint tok_idx = gid.z;
    if (pair_idx >= half_hd || head_idx >= params.n_heads || tok_idx >= params.num_patches) {
        return;
    }

    uint r = 0u;
    uint c = 0u;
    decode_qwen38_patch_rc(tok_idx, params.grid_w, params.merge_size, r, c);

    const bool is_col = (pair_idx >= freq_dim);
    const uint k = is_col ? (pair_idx - freq_dim) : pair_idx;
    const float pos = is_col ? float(c) : float(r);
    const float inv_freq = 1.0f / pow(params.rope_theta, float(2u * k) / float(half_hd));
    const float angle = pos * inv_freq;
    const float ca = cos(angle);
    const float sa = sin(angle);

    const size_t d_vis = (size_t)params.n_heads * (size_t)params.head_dim;
    const size_t head_off = (size_t)head_idx * (size_t)params.head_dim;
    const size_t dst_base = (size_t)tok_idx * d_vis + head_off;
    const size_t qkv_tok_base = (size_t)tok_idx * (3u * d_vis);

    const size_t q_src = qkv_tok_base + head_off;
    const size_t k_src = qkv_tok_base + d_vis + head_off;
    const size_t v_src = qkv_tok_base + 2u * d_vis + head_off;

    const float q0 = qkv[q_src + pair_idx];
    const float q1 = qkv[q_src + pair_idx + half_hd];
    q_out[dst_base + pair_idx] = q0 * ca - q1 * sa;
    q_out[dst_base + pair_idx + half_hd] = q0 * sa + q1 * ca;

    const float k0 = qkv[k_src + pair_idx];
    const float k1 = qkv[k_src + pair_idx + half_hd];
    k_out[dst_base + pair_idx] = k0 * ca - k1 * sa;
    k_out[dst_base + pair_idx + half_hd] = k0 * sa + k1 * ca;

    v_out[dst_base + pair_idx] = qkv[v_src + pair_idx];
    v_out[dst_base + pair_idx + half_hd] = qkv[v_src + pair_idx + half_hd];
}

// ---------------------------------------------------------------------------
// 6d. Exact PyTorch nn.GELU(): 0.5 * x * (1 + erf(x / sqrt(2)))
//     Used in Qwen3_5VisionPatchMerger (max erf error <= 1.5e-7).
// ---------------------------------------------------------------------------

inline float qwen38_erf_f32(float x) {
    const float sign_x = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float y = 1.0f - poly * exp(-ax * ax);
    return sign_x * y;
}

kernel void qwen38_vit_gelu_exact_f32(
    device const float* input [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant VitElementwiseParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.count) {
        return;
    }
    constexpr float INV_SQRT2 = 0.7071067811865475f;
    const float x = input[gid];
    out[gid] = 0.5f * x * (1.0f + qwen38_erf_f32(x * INV_SQRT2));
}

// ---------------------------------------------------------------------------
// 6e. Tiled SIMD-group GEMM with FP16 weights & FP32 activations/accum/output
//     Y[M, N] = X_f32[M, K] @ W_f16[N, K]^T + optional bias_f32[N]
//     Block tile: 32x32, K-tile 16, 4 SIMD-groups (128 threads).
// ---------------------------------------------------------------------------

kernel void qwen38_vit_linear_f16_f32(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Qwen38VitLinearParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tile_a[32 * 16];
    threadgroup float tile_b[16 * 32];
    threadgroup float tile_c[32 * 32];

    const uint block_n = tg_id.x * 32u;
    const uint block_m = tg_id.y * 32u;
    if (block_n >= params.n || block_m >= params.m) {
        return;
    }

    const uint sg_m = simd_id >> 1;
    const uint sg_n = simd_id & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_col = tid & 15u;
    const uint load_row_base = tid >> 4;

    for (uint k_base = 0u; k_base < params.k; k_base += 16u) {
        const uint gk = k_base + load_col;
        const bool k_in_bounds = (gk < params.k);

        for (uint i = 0u; i < 4u; ++i) {
            const uint r = load_row_base + i * 8u;
            const uint gm = block_m + r;
            tile_a[r * 16u + load_col] =
                (gm < params.m && k_in_bounds) ? x[(size_t)gm * (size_t)params.k + (size_t)gk] : 0.0f;
        }

        for (uint i = 0u; i < 4u; ++i) {
            const uint c = load_row_base + i * 8u;
            const uint gn = block_n + c;
            tile_b[load_col * 32u + c] =
                (gn < params.n && k_in_bounds) ? float(w[(size_t)gn * (size_t)params.k + (size_t)gk]) : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, tile_a + (sg_m * 16u + 0u) * 16u + kk, 16);
            simdgroup_load(a1, tile_a + (sg_m * 16u + 8u) * 16u + kk, 16);
            simdgroup_load(b0, tile_b + kk * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_load(b1, tile_b + kk * 32u + (sg_n * 16u + 8u), 32);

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
        const float b_val = (params.has_bias != 0u) ? bias[gn] : 0.0f;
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
// 6f. LayerNorm -> FP16 output (eliminates separate FP32->FP16 cast before NAX GEMM)
// ---------------------------------------------------------------------------
kernel void qwen38_vit_layernorm_to_f16(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant VitLayerNormParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.rows) return;

    threadgroup float sg_partials[32];
    threadgroup float tg_stats[2];

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* x_row = x + row_off;
    device half* out_row = out + row_off;

    constexpr uint MAX_REG = 16u;
    const bool use_cache = (params.dim <= tg_size * MAX_REG);
    float x_cache[MAX_REG];

    float local_sum = 0.0f;
    if (use_cache) {
        uint idx = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++idx) {
            const float xv = x_row[d];
            x_cache[idx] = xv;
            local_sum += xv;
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            local_sum += x_row[d];
        }
    }
    float sg_sum = simd_sum(local_sum);
    if (simd_lane == 0u) sg_partials[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        float total_sum = simd_sum(lane_val);
        if (simd_lane == 0u) tg_stats[0] = total_sum / float(params.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_stats[0];

    float local_var = 0.0f;
    if (use_cache) {
        uint idx = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++idx) {
            float diff = x_cache[idx] - mean;
            local_var += diff * diff;
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            float diff = x_row[d] - mean;
            local_var += diff * diff;
        }
    }
    float sg_var = simd_sum(local_var);
    if (simd_lane == 0u) sg_partials[simd_id] = sg_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        float total_var = simd_sum(lane_val);
        if (simd_lane == 0u) {
            float variance = total_var / float(params.dim);
            tg_stats[1] = 1.0f / sqrt(variance + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = tg_stats[1];

    if (use_cache) {
        uint idx = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++idx) {
            out_row[d] = half((x_cache[idx] - mean) * inv_std * weight[d] + bias[d]);
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            out_row[d] = half((x_row[d] - mean) * inv_std * weight[d] + bias[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// 6g. Vectorized FP32 -> FP16 cast for NAX ViT activation staging
// ---------------------------------------------------------------------------
kernel void qwen38_vit_cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant VitElementwiseParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint base = gid * 4u;
    if (base + 3u < params.count) {
        const float4 v = *reinterpret_cast<device const float4*>(src + base);
        *reinterpret_cast<device half4*>(dst + base) = half4(v);
    } else {
        for (uint i = base; i < params.count; ++i) {
            dst[i] = half(src[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 6h. GPU RGBA8 -> Patch Extraction (eliminates CPU temporal patch duplication & 6x upload BW)
// ---------------------------------------------------------------------------
struct Qwen38VitRgbaExtractParams {
    uint img_w;
    uint grid_h;
    uint grid_w;
    uint patch_size;
    uint temporal_patch_size;
    uint merge_size;
    uint num_patches;
    uint patch_dim;
    float mean_r;
    float mean_g;
    float mean_b;
    float inv_std_r;
    float inv_std_g;
    float inv_std_b;
    uint _pad0;
    uint _pad1;
};

template <typename OutT>
static inline void qwen38_vit_extract_rgba8_impl(
    device const uchar* rgba,
    device OutT* dst,
    constant Qwen38VitRgbaExtractParams& p,
    uint2 gid
) {
    const uint spatial_off = gid.x;
    const uint tok_idx = gid.y;
    const uint p2 = p.patch_size * p.patch_size;
    if (spatial_off >= p2 || tok_idx >= p.num_patches) return;

    const uint m = p.merge_size;
    const uint m2 = m * m;
    const uint grid_w_merged = p.grid_w / m;
    const uint block_idx = tok_idx / m2;
    const uint in_block = tok_idx - block_idx * m2;
    const uint br = block_idx / grid_w_merged;
    const uint bc = block_idx - br * grid_w_merged;
    const uint mr = in_block / m;
    const uint mc = in_block - mr * m;
    const uint pr = br * m + mr;
    const uint pc = bc * m + mc;

    const uint ph = spatial_off / p.patch_size;
    const uint pw = spatial_off - ph * p.patch_size;
    const uint y = pr * p.patch_size + ph;
    const uint x = pc * p.patch_size + pw;
    const size_t rgba_off = ((size_t)y * (size_t)p.img_w + (size_t)x) * 4ul;

    constexpr float INV255 = 1.0f / 255.0f;
    const float r = (float(rgba[rgba_off + 0ul]) * INV255 - p.mean_r) * p.inv_std_r;
    const float g = (float(rgba[rgba_off + 1ul]) * INV255 - p.mean_g) * p.inv_std_g;
    const float b = (float(rgba[rgba_off + 2ul]) * INV255 - p.mean_b) * p.inv_std_b;

    const size_t patch_base = (size_t)tok_idx * (size_t)p.patch_dim;
    const size_t tp_p2 = (size_t)p.temporal_patch_size * (size_t)p2;
    for (uint t = 0u; t < p.temporal_patch_size; ++t) {
        const size_t t_off = (size_t)t * (size_t)p2 + (size_t)spatial_off;
        dst[patch_base + 0ul * tp_p2 + t_off] = OutT(r);
        dst[patch_base + 1ul * tp_p2 + t_off] = OutT(g);
        dst[patch_base + 2ul * tp_p2 + t_off] = OutT(b);
    }
}

kernel void qwen38_vit_extract_patches_rgba8_f16(
    device const uchar* rgba [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant Qwen38VitRgbaExtractParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    qwen38_vit_extract_rgba8_impl<half>(rgba, dst, p, gid);
}

kernel void qwen38_vit_extract_patches_rgba8_f32(
    device const uchar* rgba [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Qwen38VitRgbaExtractParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    qwen38_vit_extract_rgba8_impl<float>(rgba, dst, p, gid);
}

// ---------------------------------------------------------------------------
// 6i. Apple10 NAX FP16 ViT GEMM (`half` x `half` -> FP32 accum -> FP32 or FP16 out)
//     `params.has_bias` bitmask:
//       bit 0 (1): add bias[gn]
//       bit 1 (2): fused gelu_tanh
//       bit 2 (4): fused gelu_exact
//       bit 3 (8): fused residual add (`out += val`, FP32 out only)
// ---------------------------------------------------------------------------
#if VISION_HAS_MPP_NAX
static inline uint2 vit_swizzle_tile_8x8(uint2 tg_id, uint tiles_x, uint tiles_y) {
    constexpr uint GROUP = 8u;
    const uint group_x = tg_id.x / GROUP;
    const uint group_y = tg_id.y / GROUP;
    const uint local_x = tg_id.x % GROUP;
    const uint local_y = tg_id.y % GROUP;
    const uint gx_size = min(GROUP, tiles_x - group_x * GROUP);
    const uint gy_size = min(GROUP, tiles_y - group_y * GROUP);
    const uint flat = local_y * gx_size + local_x;
    const uint swiz_x = flat / gy_size;
    const uint swiz_y = flat % gy_size;
    return uint2(group_x * GROUP + swiz_x, group_y * GROUP + swiz_y);
}

static inline float vit_apply_epilogue(float val, uint flags) {
    if ((flags & 2u) != 0u) {
        constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
        constexpr float GELU_COEFF = 0.044715f;
        const float inner = SQRT_2_OVER_PI * (val + GELU_COEFF * val * val * val);
        val = 0.5f * val * (1.0f + tanh(inner));
    } else if ((flags & 4u) != 0u) {
        constexpr float INV_SQRT2 = 0.7071067811865475f;
        val = 0.5f * val * (1.0f + qwen38_erf_f32(val * INV_SQRT2));
    }
    return val;
}

template <bool OUT_F16>
static inline void qwen38_vit_linear_nax_f16_impl(
    device const half* x,
    device const half* w,
    device const float* bias,
    device float* out_f32,
    device half* out_f16,
    constant Qwen38VitLinearParams& params,
    uint2 tg_id
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 64;
    const uint tiles_x = (params.n + 63u) / 64u;
    const uint tiles_y = (params.m + 63u) / 64u;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;

    const uint2 tile = vit_swizzle_tile_8x8(tg_id, tiles_x, tiles_y);
    const int block_n = static_cast<int>(tile.x) * TILE_N;
    const int block_m = static_cast<int>(tile.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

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

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(w), dextents<int32_t, 2>(K, N));

    const uint flags = params.has_bias;
    const bool interior = (block_m + TILE_M <= M && block_n + TILE_N <= N);

    if (interior) {
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, TILE_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);

        if constexpr (OUT_F16) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    float val = cT[i];
                    if ((flags & 1u) != 0u) val += bias[gn];
                    val = vit_apply_epilogue(val, flags);
                    out_f16[(size_t)gm * (size_t)params.n + (size_t)gn] = half(val);
                }
            }
        } else {
            auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                out_f32, dextents<int32_t, 2>(N, M));
            auto sC = tC.template slice<TILE_N, TILE_M>(block_n, block_m);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    float val = cT[i];
                    if ((flags & 1u) != 0u) val += bias[gn];
                    val = vit_apply_epilogue(val, flags);
                    if ((flags & 8u) != 0u) val += out_f32[(size_t)gm * (size_t)params.n + (size_t)gn];
                    cT[i] = val;
                }
            }
            cT.store(sC);
        }
    } else {
        auto mA = tA.slice(0, block_m);
        auto mB = tB.slice(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        op.run(mA, mB, cT);

        if constexpr (OUT_F16) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < params.n && gm < params.m) {
                        float val = cT[i];
                        if ((flags & 1u) != 0u) val += bias[gn];
                        val = vit_apply_epilogue(val, flags);
                        out_f16[(size_t)gm * (size_t)params.n + (size_t)gn] = half(val);
                    }
                }
            }
        } else {
            auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                out_f32, dextents<int32_t, 2>(N, M));
            auto mC = tC.slice(block_n, block_m);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < params.n && gm < params.m) {
                        float val = cT[i];
                        if ((flags & 1u) != 0u) val += bias[gn];
                        val = vit_apply_epilogue(val, flags);
                        if ((flags & 8u) != 0u) val += out_f32[(size_t)gm * (size_t)params.n + (size_t)gn];
                        cT[i] = val;
                    }
                }
            }
            cT.store(mC);
        }
    }
}
#endif

kernel void qwen38_vit_linear_nax_f16_f32(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Qwen38VitLinearParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
#if VISION_HAS_MPP_NAX
    qwen38_vit_linear_nax_f16_impl<false>(x, w, bias, out, nullptr, params, tg_id);
#endif
}

kernel void qwen38_vit_linear_nax_f16_f16out(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant Qwen38VitLinearParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
#if VISION_HAS_MPP_NAX
    qwen38_vit_linear_nax_f16_impl<true>(x, w, bias, nullptr, out, params, tg_id);
#endif
}
