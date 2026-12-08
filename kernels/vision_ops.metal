#include <metal_stdlib>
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

    // Pass 1: mean
    float local_sum = 0.0f;
    for (uint d = tid; d < params.dim; d += tg_size) {
        local_sum += x_row[d];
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

    // Pass 2: variance
    float local_var = 0.0f;
    for (uint d = tid; d < params.dim; d += tg_size) {
        float diff = x_row[d] - mean;
        local_var += diff * diff;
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

    // Pass 3: affine normalize
    for (uint d = tid; d < params.dim; d += tg_size) {
        out_row[d] = (x_row[d] - mean) * inv_std * weight[d] + bias[d];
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
// 4. Full Bidirectional (Non-Causal) Multi-Head SDPA (FP32)
//    Inputs Q, K, V, Out: [num_tiles, n_tokens, n_heads, head_dim]
//    Strictly block-diagonal across tiles; full [0..n_tokens) attention per tile.
//    4 SIMD-groups (128 threads) per (head, q_idx, tile) with online softmax.
// ---------------------------------------------------------------------------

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
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    const uint tile = tg_id.z;
    if (head >= params.n_heads || q_idx >= params.n_tokens || tile >= params.num_tiles) {
        return;
    }

    const size_t d_v = (size_t)params.n_heads * (size_t)params.head_dim;
    const size_t tile_base = (size_t)tile * (size_t)params.n_tokens * d_v;
    const size_t head_off = (size_t)head * (size_t)params.head_dim;
    const size_t q_base = tile_base + (size_t)q_idx * d_v + head_off;

    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];
    threadgroup float tg_factor[4];
    threadgroup float tg_acc[4][32];

    if (params.head_dim <= 256u) {
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];

        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg[c] = (d < params.head_dim) ? q[q_base + (size_t)d] : 0.0f;
            acc[c] = 0.0f;
        }

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        // Full bidirectional sweep over ALL k_pos in [0 .. n_tokens)
        for (uint k_pos = simd_id; k_pos < params.n_tokens; k_pos += 4u) {
            const size_t kv_base = tile_base + (size_t)k_pos * d_v + head_off;

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial += q_reg[c] * k[kv_base + (size_t)d];
                }
            }
            const float score = simd_sum(partial) * params.scale;

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = v[kv_base + (size_t)d];
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = acc[c] * rescale + weight * v[kv_base + (size_t)d];
                    }
                }
                sg_max = new_max;
            }
        }

        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            float g_sum = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    float f = exp(tg_max[s] - g_max);
                    tg_factor[s] = f;
                    g_sum += tg_sum[s] * f;
                } else {
                    tg_factor[s] = 0.0f;
                }
            }
            tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_g_sum = tg_sum[0];
        const float my_factor = tg_factor[simd_id];
        for (uint c = 0u; c < num_chunks; ++c) {
            tg_acc[simd_id][simd_lane] = acc[c] * my_factor;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    float total = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
                    out[q_base + (size_t)d] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // General fallback for head_dim > 256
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
