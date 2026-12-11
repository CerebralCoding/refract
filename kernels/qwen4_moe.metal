#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define QWEN4_HAS_MPP_NAX 1
#else
#define QWEN4_HAS_MPP_NAX 0
#endif

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>((uint)bits << 16);
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

// ============================================================================
// 1. Native MLX Affine U8 Group-64 Linear & Embedding Kernels
//    w[r, k] = float(w_u8[r, k]) * bf16_to_f32(scales[r, k/64]) + bf16_to_f32(biases[r, k/64])
// ============================================================================

struct AffineLinearParams {
    uint m;      // batch / sequence rows
    uint n;      // output rows
    uint k;      // input cols (multiple of 64)
    uint groups; // k / 64
};

// Fast 8-bytes/lane (2 x uchar4 = 1/8 of a 64-element affine group) helper.
// 8 lanes cover one 64-element affine group; 32 lanes cover 4 groups (256 elements) per step!
static inline void a8g64_dot8_lane(
    device const uchar* w_ptr,
    device const float* x_ptr,
    float s,
    float b,
    thread float& acc)
{
    const uchar4 w0 = *reinterpret_cast<device const uchar4*>(w_ptr);
    const uchar4 w1 = *reinterpret_cast<device const uchar4*>(w_ptr + 4u);
    const float4 x0 = *reinterpret_cast<device const float4*>(x_ptr);
    const float4 x1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
    const float d = dot(float4(w0), x0) + dot(float4(w1), x1);
    const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    acc = fma(d, s, fma(sx, b, acc));
}

// Dedicated M = 1 Affine U8 Group-64 GEMV (4 rows per TG, 4 groups = 256 elements/iter per SG).
// 100% scalar register accumulator — zero local arrays, zero DRAM stack spills!
kernel void qwen4_a8g64_mv_f32(
    device const float* x          [[buffer(0)]],
    device const uchar* w          [[buffer(1)]],
    device const ushort* scales    [[buffer(2)]],
    device const ushort* biases    [[buffer(3)]],
    device float* out              [[buffer(4)]],
    constant AffineLinearParams& p [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.n) return;

    const uint K = p.k;
    const uint G = p.groups;
    device const uchar* w_row = w + (ulong)row * (ulong)K;
    device const ushort* s_row = scales + (ulong)row * (ulong)G;
    device const ushort* b_row = biases + (ulong)row * (ulong)G;

    const uint lane_in_grp = simd_lane & 7u; // 0..7 (each lane = 8 bytes)
    const uint grp_off = simd_lane >> 3;     // 0..3 (4 groups per iter)
    const uint col_off = lane_in_grp * 8u;

    float acc = 0.0f;
    uint g = 0u;
    for (; g + 3u < G; g += 4u) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        a8g64_dot8_lane(w_row + col, x + col, bf16_to_f32(s_row[cg]), bf16_to_f32(b_row[cg]), acc);
    }
    if (g + grp_off < G) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        a8g64_dot8_lane(w_row + col, x + col, bf16_to_f32(s_row[cg]), bf16_to_f32(b_row[cg]), acc);
    }

    const float total = simd_sum(acc);
    if (simd_lane == 0u) out[row] = total;
}

// High-ILP 2-rows-per-SG (8 rows/TG) M = 1 Affine U8 Group-64 GEMV:
// Reads `x` ONCE per 2 output rows and overlaps two independent uchar8 memory streams!
kernel void qwen4_a8g64_mv2_f32(
    device const float* x          [[buffer(0)]],
    device const uchar* w          [[buffer(1)]],
    device const ushort* scales    [[buffer(2)]],
    device const ushort* biases    [[buffer(3)]],
    device float* out              [[buffer(4)]],
    constant AffineLinearParams& p [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.n) return;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint K = p.k;
    const uint G = p.groups;
    device const uchar* w_row0 = w + (ulong)r0 * (ulong)K;
    device const ushort* s_row0 = scales + (ulong)r0 * (ulong)G;
    device const ushort* b_row0 = biases + (ulong)r0 * (ulong)G;
    device const uchar* w_row1 = w + (ulong)r1 * (ulong)K;
    device const ushort* s_row1 = scales + (ulong)r1 * (ulong)G;
    device const ushort* b_row1 = biases + (ulong)r1 * (ulong)G;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint g = 0u;
    for (; g + 3u < G; g += 4u) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 x0 = *reinterpret_cast<device const float4*>(x + col);
        const float4 x1 = *reinterpret_cast<device const float4*>(x + col + 4u);
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const float4 wa0 = float4(*reinterpret_cast<device const uchar4*>(w_row0 + col));
        const float4 wa1 = float4(*reinterpret_cast<device const uchar4*>(w_row0 + col + 4u));
        acc0 = fma(dot(wa0, x0) + dot(wa1, x1), bf16_to_f32(s_row0[cg]), fma(sx, bf16_to_f32(b_row0[cg]), acc0));

        const float4 wb0 = float4(*reinterpret_cast<device const uchar4*>(w_row1 + col));
        const float4 wb1 = float4(*reinterpret_cast<device const uchar4*>(w_row1 + col + 4u));
        acc1 = fma(dot(wb0, x0) + dot(wb1, x1), bf16_to_f32(s_row1[cg]), fma(sx, bf16_to_f32(b_row1[cg]), acc1));
    }
    if (g + grp_off < G) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 x0 = *reinterpret_cast<device const float4*>(x + col);
        const float4 x1 = *reinterpret_cast<device const float4*>(x + col + 4u);
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const float4 wa0 = float4(*reinterpret_cast<device const uchar4*>(w_row0 + col));
        const float4 wa1 = float4(*reinterpret_cast<device const uchar4*>(w_row0 + col + 4u));
        acc0 = fma(dot(wa0, x0) + dot(wa1, x1), bf16_to_f32(s_row0[cg]), fma(sx, bf16_to_f32(b_row0[cg]), acc0));

        const float4 wb0 = float4(*reinterpret_cast<device const uchar4*>(w_row1 + col));
        const float4 wb1 = float4(*reinterpret_cast<device const uchar4*>(w_row1 + col + 4u));
        acc1 = fma(dot(wb0, x0) + dot(wb1, x1), bf16_to_f32(s_row1[cg]), fma(sx, bf16_to_f32(b_row1[cg]), acc1));
    }

    const float tot0 = simd_sum(acc0);
    const float tot1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        out[r0] = tot0;
        if (has_r1) out[r1] = tot1;
    }
}

struct MvHcInjectParams {
    uint n;       // D
    uint k;       // input dim
    uint groups;  // k / 64
    uint hc_count;
};

// Fused M = 1 Affine GEMV (2 rows/SG) + HyperConnection residual inject (`hyper[c, r] += inject[c] * y[r]`).
// Eliminates `sub_out` write/read + separate `hc_inject` dispatch & barrier on all 40 attention/GDN outputs!
kernel void qwen4_a8g64_mv_hc_inject_f32(
    device const float* x          [[buffer(0)]],
    device const uchar* w          [[buffer(1)]],
    device const ushort* scales    [[buffer(2)]],
    device const ushort* biases    [[buffer(3)]],
    device const float* inject     [[buffer(4)]], // [hc_count]
    device float* hyper            [[buffer(5)]], // [hc_count, D] in-place
    constant MvHcInjectParams& p   [[buffer(6)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.n) return;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint K = p.k;
    const uint G = p.groups;
    device const uchar* w_row0 = w + (ulong)r0 * (ulong)K;
    device const ushort* s_row0 = scales + (ulong)r0 * (ulong)G;
    device const ushort* b_row0 = biases + (ulong)r0 * (ulong)G;
    device const uchar* w_row1 = w + (ulong)r1 * (ulong)K;
    device const ushort* s_row1 = scales + (ulong)r1 * (ulong)G;
    device const ushort* b_row1 = biases + (ulong)r1 * (ulong)G;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint g = 0u;
    for (; g + 3u < G; g += 4u) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 x0 = *reinterpret_cast<device const float4*>(x + col);
        const float4 x1 = *reinterpret_cast<device const float4*>(x + col + 4u);
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const float4 wa0 = float4(*reinterpret_cast<device const uchar4*>(w_row0 + col));
        const float4 wa1 = float4(*reinterpret_cast<device const uchar4*>(w_row0 + col + 4u));
        acc0 = fma(dot(wa0, x0) + dot(wa1, x1), bf16_to_f32(s_row0[cg]), fma(sx, bf16_to_f32(b_row0[cg]), acc0));

        const float4 wb0 = float4(*reinterpret_cast<device const uchar4*>(w_row1 + col));
        const float4 wb1 = float4(*reinterpret_cast<device const uchar4*>(w_row1 + col + 4u));
        acc1 = fma(dot(wb0, x0) + dot(wb1, x1), bf16_to_f32(s_row1[cg]), fma(sx, bf16_to_f32(b_row1[cg]), acc1));
    }
    if (g + grp_off < G) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 x0 = *reinterpret_cast<device const float4*>(x + col);
        const float4 x1 = *reinterpret_cast<device const float4*>(x + col + 4u);
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const float4 wa0 = float4(*reinterpret_cast<device const uchar4*>(w_row0 + col));
        const float4 wa1 = float4(*reinterpret_cast<device const uchar4*>(w_row0 + col + 4u));
        acc0 = fma(dot(wa0, x0) + dot(wa1, x1), bf16_to_f32(s_row0[cg]), fma(sx, bf16_to_f32(b_row0[cg]), acc0));

        const float4 wb0 = float4(*reinterpret_cast<device const uchar4*>(w_row1 + col));
        const float4 wb1 = float4(*reinterpret_cast<device const uchar4*>(w_row1 + col + 4u));
        acc1 = fma(dot(wb0, x0) + dot(wb1, x1), bf16_to_f32(s_row1[cg]), fma(sx, bf16_to_f32(b_row1[cg]), acc1));
    }

    const float tot0 = simd_sum(acc0);
    const float tot1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = inject[c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv * tot0;
            if (has_r1) hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv * tot1;
        }
    }
}

struct HcDownMvParams {
    uint down_rows; // lowrank + (use_combine ? hc_count : 0)
    uint hc_dim;    // hc_count * D
    uint groups;    // hc_dim / 64
    uint lowrank;
    uint hc_count;
    uint use_combine;
};

// Fused M = 1 Split-K `hc_down` + `hc_down_act` (`silu(v/hc)` -> `low_out`, `2*sigmoid(v/hc)` -> `inject_out`).
// Eliminates 81 dispatches + 81 barriers per token!
kernel void qwen4_hc_down_act_mv_f32(
    device const float* normed     [[buffer(0)]], // [hc_dim]
    device const uchar* w          [[buffer(1)]], // [down_rows, hc_dim]
    device const ushort* scales    [[buffer(2)]],
    device const ushort* biases    [[buffer(3)]],
    device float* low_out          [[buffer(4)]], // [lowrank]
    device float* inject_out       [[buffer(5)]], // [hc_count]
    constant HcDownMvParams& p     [[buffer(6)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.down_rows) return;
    const uint K = p.hc_dim;
    const uint G = p.groups;
    device const uchar* w_row = w + (ulong)row * (ulong)K;
    device const ushort* s_row = scales + (ulong)row * (ulong)G;
    device const ushort* b_row = biases + (ulong)row * (ulong)G;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    float acc = 0.0f;
    for (uint g = simd_id * 4u + grp_off; g < G; g += 16u) {
        const uint col = g * 64u + col_off;
        a8g64_dot8_lane(w_row + col, normed + col, bf16_to_f32(s_row[g]), bf16_to_f32(b_row[g]), acc);
    }

    const float sg_tot = simd_sum(acc);
    threadgroup float sg_buf[4];
    if (simd_lane == 0u) sg_buf[simd_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && simd_lane == 0u) {
        const float v = (sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3]) / (float)p.hc_count;
        if (row < p.lowrank) {
            low_out[row] = fast_silu(v);
        } else if (p.use_combine) {
            inject_out[row - p.lowrank] = 2.0f * fast_sigmoid(v);
        }
    }
}

struct HcUpMixMvParams {
    uint d;
    uint lowrank;
    uint groups;   // lowrank / 64
    uint hc_count;
};

// Fused M = 1 `hc_up` + `hc_mix_reduce` (`mixed[d] = (1/hc) * sum_c sigmoid(W_up[c*D + d] . low) * normed[c*D + d]`).
// When `lowrank == 256`, all 256 elements of `low` live in 8 registers per lane (zero loop over K!).
// Eliminates 81 dispatches + 81 barriers + 100% of `hc_up` buffer traffic per token!
kernel void qwen4_hc_up_mix_mv_f32(
    device const float* low        [[buffer(0)]], // [lowrank]
    device const float* normed     [[buffer(1)]], // [hc_count * D]
    device const uchar* w          [[buffer(2)]], // [hc_count * D, lowrank]
    device const ushort* scales    [[buffer(3)]], // [hc_count * D, groups]
    device const ushort* biases    [[buffer(4)]], // [hc_count * D, groups]
    device float* mixed_out        [[buffer(5)]], // [D]
    constant HcUpMixMvParams& p    [[buffer(6)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint d_col = tg_id * 4u + simd_id;
    if (d_col >= p.d) return;

    const uint K = p.lowrank;
    const uint G = p.groups;
    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    float mixed_acc = 0.0f;
    if (G <= 4u) {
        // Fast register-cached path for lowrank <= 256 (Qwen4-35B-A3B has lowrank = 256 -> G = 4 exact!)
        const bool active_lane = (grp_off < G);
        const uint col = grp_off * 64u + col_off;
        const float4 l0 = active_lane ? *reinterpret_cast<device const float4*>(low + col) : float4(0.0f);
        const float4 l1 = active_lane ? *reinterpret_cast<device const float4*>(low + col + 4u) : float4(0.0f);
        const float sl = (l0.x + l0.y + l0.z + l0.w) + (l1.x + l1.y + l1.z + l1.w);

        for (uint c = 0u; c < p.hc_count; ++c) {
            const uint row = c * p.d + d_col;
            float acc = 0.0f;
            if (active_lane) {
                device const uchar* w_ptr = w + (ulong)row * (ulong)K + col;
                const float4 w0 = float4(*reinterpret_cast<device const uchar4*>(w_ptr));
                const float4 w1 = float4(*reinterpret_cast<device const uchar4*>(w_ptr + 4u));
                const float s = bf16_to_f32(scales[(ulong)row * (ulong)G + (ulong)grp_off]);
                const float b = bf16_to_f32(biases[(ulong)row * (ulong)G + (ulong)grp_off]);
                acc = fma(dot(w0, l0) + dot(w1, l1), s, sl * b);
            }
            const float up_v = simd_sum(acc);
            if (simd_lane == 0u) {
                mixed_acc += fast_sigmoid(up_v) * normed[row];
            }
        }
    } else {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const uint row = c * p.d + d_col;
            device const uchar* w_row = w + (ulong)row * (ulong)K;
            device const ushort* s_row = scales + (ulong)row * (ulong)G;
            device const ushort* b_row = biases + (ulong)row * (ulong)G;
            float acc = 0.0f;
            for (uint g = 0u; g < G; g += 4u) {
                const uint cg = g + grp_off;
                if (cg < G) {
                    const uint col = cg * 64u + col_off;
                    a8g64_dot8_lane(w_row + col, low + col, bf16_to_f32(s_row[cg]), bf16_to_f32(b_row[cg]), acc);
                }
            }
            const float up_v = simd_sum(acc);
            if (simd_lane == 0u) {
                mixed_acc += fast_sigmoid(up_v) * normed[row];
            }
        }
    }
    if (simd_lane == 0u) {
        mixed_out[d_col] = mixed_acc / (float)p.hc_count;
    }
}

// Split-K M = 1 Affine U8 Group-64 GEMV for low-N / large-K projections (e.g., hc_down [260, 8192],
// k_proj/v_proj [512, 2048], in_proj_a/b [32, 2048]): 1 output row per TG, 4 SGs split K!
kernel void qwen4_a8g64_mv_splitk_f32(
    device const float* x          [[buffer(0)]],
    device const uchar* w          [[buffer(1)]],
    device const ushort* scales    [[buffer(2)]],
    device const ushort* biases    [[buffer(3)]],
    device float* out              [[buffer(4)]],
    constant AffineLinearParams& p [[buffer(5)]],
    uint row                       [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.n) return;

    const uint K = p.k;
    const uint G = p.groups;
    device const uchar* w_row = w + (ulong)row * (ulong)K;
    device const ushort* s_row = scales + (ulong)row * (ulong)G;
    device const ushort* b_row = biases + (ulong)row * (ulong)G;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    float acc = 0.0f;
    // 4 SGs stride by 16 groups (1024 elements) per iteration!
    for (uint g = simd_id * 4u + grp_off; g < G; g += 16u) {
        const uint col = g * 64u + col_off;
        a8g64_dot8_lane(w_row + col, x + col, bf16_to_f32(s_row[g]), bf16_to_f32(b_row[g]), acc);
    }

    const float sg_tot = simd_sum(acc);
    threadgroup float sg_buf[4];
    if (simd_lane == 0u) sg_buf[simd_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && simd_lane == 0u) {
        out[row] = sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3];
    }
}

// Compile-time unrolled M = 2, 3, 4 weight-reusing GEMM (for MTP speculative verify!):
// Reads each uchar8 weight + BF16 scale/bias ONCE and accumulates into pure hardware registers!
template <uint M_CONST>
static inline void qwen4_a8g64_fixedm_impl(
    device const float* x,
    device const uchar* w,
    device const ushort* scales,
    device const ushort* biases,
    device float* out,
    constant AffineLinearParams& p,
    uint tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.n) return;

    const uint K = p.k;
    const uint G = p.groups;
    device const uchar* w_row = w + (ulong)row * (ulong)K;
    device const ushort* s_row = scales + (ulong)row * (ulong)G;
    device const ushort* b_row = biases + (ulong)row * (ulong)G;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    uint g = 0u;
    for (; g + 3u < G; g += 4u) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 w0 = float4(*reinterpret_cast<device const uchar4*>(w_row + col));
        const float4 w1 = float4(*reinterpret_cast<device const uchar4*>(w_row + col + 4u));
        const float s = bf16_to_f32(s_row[cg]);
        const float b = bf16_to_f32(b_row[cg]);

        {
            const float4 x0 = *reinterpret_cast<device const float4*>(x + col);
            const float4 x1 = *reinterpret_cast<device const float4*>(x + col + 4u);
            a0 = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, a0));
        }
        if (M_CONST >= 2u) {
            device const float* xp = x + (ulong)K + col;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            a1 = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, a1));
        }
        if (M_CONST >= 3u) {
            device const float* xp = x + (ulong)(2u * K) + col;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            a2 = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, a2));
        }
        if (M_CONST >= 4u) {
            device const float* xp = x + (ulong)(3u * K) + col;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            a3 = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, a3));
        }
    }
    if (g + grp_off < G) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 w0 = float4(*reinterpret_cast<device const uchar4*>(w_row + col));
        const float4 w1 = float4(*reinterpret_cast<device const uchar4*>(w_row + col + 4u));
        const float s = bf16_to_f32(s_row[cg]);
        const float b = bf16_to_f32(b_row[cg]);

        {
            const float4 x0 = *reinterpret_cast<device const float4*>(x + col);
            const float4 x1 = *reinterpret_cast<device const float4*>(x + col + 4u);
            a0 = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, a0));
        }
        if (M_CONST >= 2u) {
            device const float* xp = x + (ulong)K + col;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            a1 = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, a1));
        }
        if (M_CONST >= 3u) {
            device const float* xp = x + (ulong)(2u * K) + col;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            a2 = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, a2));
        }
        if (M_CONST >= 4u) {
            device const float* xp = x + (ulong)(3u * K) + col;
            const float4 x0 = *reinterpret_cast<device const float4*>(xp);
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            a3 = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, a3));
        }
    }

    const float t0 = simd_sum(a0);
    if (simd_lane == 0u) out[row] = t0;
    if (M_CONST >= 2u) {
        const float t1 = simd_sum(a1);
        if (simd_lane == 0u) out[(ulong)p.n + row] = t1;
    }
    if (M_CONST >= 3u) {
        const float t2 = simd_sum(a2);
        if (simd_lane == 0u) out[(ulong)(2u * p.n) + row] = t2;
    }
    if (M_CONST >= 4u) {
        const float t3 = simd_sum(a3);
        if (simd_lane == 0u) out[(ulong)(3u * p.n) + row] = t3;
    }
}

kernel void qwen4_a8g64_m2_f32(
    device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]], constant AffineLinearParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    qwen4_a8g64_fixedm_impl<2u>(x, w, scales, biases, out, p, tg_id, simd_lane, simd_id);
}

kernel void qwen4_a8g64_m3_f32(
    device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]], constant AffineLinearParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    qwen4_a8g64_fixedm_impl<3u>(x, w, scales, biases, out, p, tg_id, simd_lane, simd_id);
}

kernel void qwen4_a8g64_m4_f32(
    device const float* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]], constant AffineLinearParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]])
{
    qwen4_a8g64_fixedm_impl<4u>(x, w, scales, biases, out, p, tg_id, simd_lane, simd_id);
}

// General Small-M (M = 5..8) weight-reusing affine-g64 GEMM using explicit scalar registers (zero stack spills!).
kernel void qwen4_a8g64_smallm_f32(
    device const float* x        [[buffer(0)]],
    device const uchar* w        [[buffer(1)]],
    device const ushort* scales  [[buffer(2)]],
    device const ushort* biases  [[buffer(3)]],
    device float* out            [[buffer(4)]],
    constant AffineLinearParams& p [[buffer(5)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.n) return;

    const uint M = p.m;
    const uint K = p.k;
    const uint G = p.groups;

    device const uchar* w_row = w + (ulong)row * (ulong)K;
    device const ushort* s_row = scales + (ulong)row * (ulong)G;
    device const ushort* b_row = biases + (ulong)row * (ulong)G;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    for (uint g = 0u; g < G; g += 4u) {
        const uint cg = g + grp_off;
        if (cg >= G) break;
        const uint col = cg * 64u + col_off;
        const float4 w0 = float4(*reinterpret_cast<device const uchar4*>(w_row + col));
        const float4 w1 = float4(*reinterpret_cast<device const uchar4*>(w_row + col + 4u));
        const float s = bf16_to_f32(s_row[cg]);
        const float b = bf16_to_f32(b_row[cg]);

#define ACC_ROW(IDX, VAR) \
        if (M > IDX) { \
            device const float* xp = x + (ulong)(IDX * K) + col; \
            const float4 x0 = *reinterpret_cast<device const float4*>(xp); \
            const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u); \
            VAR = fma(dot(w0, x0) + dot(w1, x1), s, fma((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w), b, VAR)); \
        }
        ACC_ROW(0u, a0); ACC_ROW(1u, a1); ACC_ROW(2u, a2); ACC_ROW(3u, a3);
        ACC_ROW(4u, a4); ACC_ROW(5u, a5); ACC_ROW(6u, a6); ACC_ROW(7u, a7);
#undef ACC_ROW
    }

#define STORE_ROW(IDX, VAR) \
    if (M > IDX) { \
        const float tot = simd_sum(VAR); \
        if (simd_lane == 0u) out[(ulong)(IDX * p.n) + row] = tot; \
    }
    STORE_ROW(0u, a0); STORE_ROW(1u, a1); STORE_ROW(2u, a2); STORE_ROW(3u, a3);
    STORE_ROW(4u, a4); STORE_ROW(5u, a5); STORE_ROW(6u, a6); STORE_ROW(7u, a7);
#undef STORE_ROW
}

// Batched Prefill Affine U8 Group-64 GEMM (BM=32, BN=64, BK=64 = exact affine group!).
// Uses Apple M5+ NAX matmul2d (half x half -> float) with simdgroup_half8x8 fallback.
struct AffineGemmShared {
    half a_tile[32][64];
    half b_tile[64][64];
#if !QWEN4_HAS_MPP_NAX
    float c_tile[32][64];
#endif
};

kernel void qwen4_a8g64_gemm_prefill(
    device const float* x        [[buffer(0)]],
    device const uchar* w        [[buffer(1)]],
    device const ushort* scales  [[buffer(2)]],
    device const ushort* biases  [[buffer(3)]],
    device float* out            [[buffer(4)]],
    constant AffineLinearParams& p [[buffer(5)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup AffineGemmShared sh;
    const uint n0 = tg_id.x * 64u;
    const uint m0 = tg_id.y * 32u;
    if (n0 >= p.n || m0 >= p.m) return;

    const uint K = p.k;
    const uint G = p.groups;
    const uint tid = simd_id * 32u + simd_lane; // 0..127

#if QWEN4_HAS_MPP_NAX
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.a_tile[0][0], dextents<int32_t, 2>(64, 32));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.b_tile[0][0], dextents<int32_t, 2>(64, 64));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint g = 0u; g < G; ++g) {
        const uint k0 = g * 64u;
        // Load A[32, 64]: 128 threads, each loads 4 floats (16 threads per row * 8 rows per pass -> 4 passes)
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint r = pass * 8u + (tid >> 4);
            const uint c4 = (tid & 15u) * 4u;
            const uint gm = m0 + r;
            if (gm < p.m) {
                const float4 xv = *reinterpret_cast<device const float4*>(x + (ulong)gm * (ulong)K + (ulong)(k0 + c4));
                *reinterpret_cast<threadgroup half4*>(&sh.a_tile[r][c4]) = half4(xv);
            } else {
                *reinterpret_cast<threadgroup half4*>(&sh.a_tile[r][c4]) = half4(0.0h);
            }
        }
        // Dequantize B[64, 64] (exact group g!): 128 threads, 8 passes of 8 rows * 16 uchar4s
        for (uint pass = 0u; pass < 8u; ++pass) {
            const uint r = pass * 8u + (tid >> 4);
            const uint c4 = (tid & 15u) * 4u;
            const uint gn = n0 + r;
            if (gn < p.n) {
                const uchar4 wv = *reinterpret_cast<device const uchar4*>(w + (ulong)gn * (ulong)K + (ulong)(k0 + c4));
                const float s = bf16_to_f32(scales[(ulong)gn * (ulong)G + (ulong)g]);
                const float b = bf16_to_f32(biases[(ulong)gn * (ulong)G + (ulong)g]);
                const float4 wf = float4(wv) * s + b;
                *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(wf);
            } else {
                *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint c = (uint)idx[0];
            const uint gm = m0 + r;
            const uint gn = n0 + c;
            if (gm < p.m && gn < p.n) {
                out[(ulong)gm * (ulong)p.n + (ulong)gn] = cT[i];
            }
        }
    }
#else
    // Non-NAX fallback using simdgroup_float8x8: 4 SGs tile 32x64 as 2x2 grid of 16x32 blocks
    const uint sg_m = (simd_id >> 1) * 16u;
    const uint sg_n = (simd_id & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < G; ++g) {
        const uint k0 = g * 64u;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint r = pass * 8u + (tid >> 4);
            const uint c4 = (tid & 15u) * 4u;
            const uint gm = m0 + r;
            if (gm < p.m) {
                const float4 xv = *reinterpret_cast<device const float4*>(x + (ulong)gm * (ulong)K + (ulong)(k0 + c4));
                *reinterpret_cast<threadgroup half4*>(&sh.a_tile[r][c4]) = half4(xv);
            } else {
                *reinterpret_cast<threadgroup half4*>(&sh.a_tile[r][c4]) = half4(0.0h);
            }
        }
        for (uint pass = 0u; pass < 8u; ++pass) {
            const uint r = pass * 8u + (tid >> 4);
            const uint c4 = (tid & 15u) * 4u;
            const uint gn = n0 + r;
            if (gn < p.n) {
                const uchar4 wv = *reinterpret_cast<device const uchar4*>(w + (ulong)gn * (ulong)K + (ulong)(k0 + c4));
                const float s = bf16_to_f32(scales[(ulong)gn * (ulong)G + (ulong)g]);
                const float b = bf16_to_f32(biases[(ulong)gn * (ulong)G + (ulong)g]);
                *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(float4(wv) * s + b);
            } else {
                *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &sh.a_tile[sg_m + 0u][kk], 64u);
            simdgroup_load(a1, &sh.a_tile[sg_m + 8u][kk], 64u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bj;
                simdgroup_load(bj, &sh.b_tile[sg_n + j * 8u][kk], 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], &sh.c_tile[sg_m + i * 8u][sg_n + j * 8u], 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0u; pass < 16u; ++pass) {
        const uint r = pass * 2u + (tid >> 6);
        const uint c = tid & 63u;
        if (m0 + r < p.m && n0 + c < p.n) {
            out[(ulong)(m0 + r) * (ulong)p.n + (ulong)(n0 + c)] = sh.c_tile[r][c];
        }
    }
#endif
}

// Token embedding lookup from Affine U8 Group-64 `embed_tokens` -> tiles to `[seq, hc_count, D]`
// (set hc_count = 1 for single-stream embedding lookup, e.g. MTP!).
struct EmbedTileParams {
    uint seq_len;
    uint d;
    uint groups;
    uint hc_count;
};

kernel void qwen4_embed_tile_a8g64(
    device const uint* tokens     [[buffer(0)]],
    device const uchar* w         [[buffer(1)]],
    device const ushort* scales   [[buffer(2)]],
    device const ushort* biases   [[buffer(3)]],
    device float* out             [[buffer(4)]],
    constant EmbedTileParams& p   [[buffer(5)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const uint tok = tokens[m];
    const uint g = col >> 6;
    const float wv = (float)w[(ulong)tok * (ulong)p.d + (ulong)col];
    const float s = bf16_to_f32(scales[(ulong)tok * (ulong)p.groups + (ulong)g]);
    const float b = bf16_to_f32(biases[(ulong)tok * (ulong)p.groups + (ulong)g]);
    const float val = wv * s + b;
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = val;
    }
}

// ============================================================================
// 2. Hyper-Connections & Group RMSNorm Kernels
// ============================================================================

struct GroupRmsNormParams {
    uint seq_len;
    uint groups;     // e.g. hc_count = 4, or 1 for plain RMSNorm
    uint group_size; // e.g. D = 2048
    float eps;
};

kernel void qwen4_group_rmsnorm_bf16(
    device const float* x       [[buffer(0)]],
    device const ushort* weight [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant GroupRmsNormParams& p [[buffer(3)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint2 tg_size2              [[threads_per_threadgroup]])
{
    const uint tg_size = tg_size2.x;
    const uint grp = tg_id.x;
    const uint m = tg_id.y;
    if (grp >= p.groups || m >= p.seq_len) return;

    const ulong w_base = (ulong)grp * (ulong)p.group_size;
    const ulong x_base = (ulong)m * (ulong)(p.groups * p.group_size) + w_base;

    float local_sq = 0.0f;
    for (uint i = tid; i < p.group_size; i += tg_size) {
        const float v = x[x_base + i];
        local_sq += v * v;
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sums[8];
    if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sgs = (tg_size + 31u) >> 5;
    float total_sq = 0.0f;
    for (uint s = 0u; s < num_sgs; ++s) total_sq += sg_sums[s];
    const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

    for (uint i = tid; i < p.group_size; i += tg_size) {
        out[x_base + i] = x[x_base + i] * inv_rms * bf16_to_f32(weight[w_base + i]);
    }
}

struct HcDownActParams {
    uint seq_len;
    uint lowrank;
    uint hc_count;
    uint use_combine;
};

kernel void qwen4_hc_down_act(
    device const float* down_in [[buffer(0)]],
    device float* low_out       [[buffer(1)]],
    device float* inject_out    [[buffer(2)]],
    constant HcDownActParams& p [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    const uint down_dim = p.lowrank + (p.use_combine ? p.hc_count : 0u);
    if (col >= down_dim || m >= p.seq_len) return;

    const float inv_hc = 1.0f / (float)p.hc_count;
    const float v = down_in[(ulong)m * (ulong)down_dim + (ulong)col] * inv_hc;
    if (col < p.lowrank) {
        low_out[(ulong)m * (ulong)p.lowrank + (ulong)col] = fast_silu(v);
    } else if (p.use_combine) {
        const uint c = col - p.lowrank;
        inject_out[(ulong)m * (ulong)p.hc_count + (ulong)c] = 2.0f * fast_sigmoid(v);
    }
}

struct HcMixParams {
    uint seq_len;
    uint d;
    uint hc_count;
    uint _pad;
};

kernel void qwen4_hc_mix_reduce(
    device const float* normed [[buffer(0)]],
    device const float* up_out [[buffer(1)]],
    device float* mixed        [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    float acc = 0.0f;
    for (uint c = 0u; c < p.hc_count; ++c) {
        const ulong idx = base + (ulong)c * (ulong)p.d + (ulong)col;
        acc += fast_sigmoid(up_out[idx]) * normed[idx];
    }
    mixed[(ulong)m * (ulong)p.d + (ulong)col] = acc / (float)p.hc_count;
}

kernel void qwen4_hc_inject(
    device float* hyper        [[buffer(0)]],
    device const float* sub    [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const float sv = sub[(ulong)m * (ulong)p.d + (ulong)col];
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    const ulong ibase = (ulong)m * (ulong)p.hc_count;
    for (uint c = 0u; c < p.hc_count; ++c) {
        hyper[base + (ulong)c * (ulong)p.d + (ulong)col] += inject[ibase + c] * sv;
    }
}

// ============================================================================
// 3. PLE / Engram Gating & Dilated Depthwise Conv1d
// ============================================================================

kernel void qwen4_ple_gate(
    device const float* key_norm   [[buffer(0)]],
    device const float* query_norm [[buffer(1)]],
    device const float* value      [[buffer(2)]],
    device float* gated_out        [[buffer(3)]],
    constant HcMixParams& p        [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint2 tg_size2                 [[threads_per_threadgroup]])
{
    const uint tg_size = tg_size2.x;
    const uint c = tg_id.x;
    const uint m = tg_id.y;
    if (c >= p.hc_count || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.hc_count + (ulong)c) * (ulong)p.d;
    const ulong vbase = (ulong)m * (ulong)p.d;

    float local_dot = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        local_dot += key_norm[base + i] * query_norm[base + i];
    }
    local_dot = simd_sum(local_dot);
    threadgroup float sg_dots[8];
    if (simd_lane == 0u) sg_dots[simd_id] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sgs = (tg_size + 31u) >> 5;
    float dot_tot = 0.0f;
    for (uint s = 0u; s < num_sgs; ++s) dot_tot += sg_dots[s];

    const float raw_g = dot_tot * rsqrt((float)p.d);
    const float sign_g = (raw_g > 0.0f) ? 1.0f : ((raw_g < 0.0f) ? -1.0f : 0.0f);
    const float g_sig = fast_sigmoid(sqrt(max(fabs(raw_g), 1e-6f)) * sign_g);

    for (uint i = tid; i < p.d; i += tg_size) {
        gated_out[base + i] = g_sig * value[vbase + i];
    }
}

struct PleConvParams {
    uint seq_len;
    uint hc_dim;
    uint k_size;     // 4
    uint dilation;   // 3
    uint state_len;  // (k_size - 1) * dilation = 9
    uint _pad;
};

// Dilated causal depthwise conv1d + SiLU + residual add into `hyper`, updating `conv_state` in-place.
// Also optionally saves a copy of the pre-update `conv_state` when `save_state` is non-null (speculative verify).
kernel void qwen4_ple_dilated_conv1d_add(
    device float* hyper            [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device const ushort* conv_w    [[buffer(3)]],
    device float* conv_state       [[buffer(4)]], // [state_len, hc_dim]
    constant PleConvParams& p      [[buffer(5)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;

    const uint K = p.k_size;
    const uint D = p.dilation;
    const uint SL = p.state_len;
    const uint S = p.seq_len;

    float w[8];
    for (uint t = 0u; t < K; ++t) {
        w[t] = bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)t]);
    }
    float st[16];
    for (uint i = 0u; i < SL; ++i) {
        st[i] = conv_state[(ulong)i * (ulong)p.hc_dim + (ulong)ch];
    }

    for (uint m = 0u; m < S; ++m) {
        const ulong idx = (ulong)m * (ulong)p.hc_dim + (ulong)ch;
        const float cur = conv_in[idx];
        float acc = 0.0f;
        for (uint t = 0u; t < K - 1u; ++t) {
            const uint tap = t * D;
            const float x_tap = (m >= SL - tap)
                ? conv_in[(ulong)(m - (SL - tap)) * (ulong)p.hc_dim + (ulong)ch]
                : st[tap + m];
            acc += x_tap * w[t];
        }
        acc += cur * w[K - 1u];
        hyper[idx] += gated[idx] + fast_silu(acc);
    }

    // Write final `state_len` frames into `conv_state`
    for (uint i = 0u; i < SL; ++i) {
        float v;
        if (S >= SL - i) {
            const uint src_m = S - (SL - i);
            v = conv_in[(ulong)src_m * (ulong)p.hc_dim + (ulong)ch];
        } else {
            v = st[i + S];
        }
        conv_state[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v;
    }
}

// ============================================================================
// 4. GDN Sigmoid-Gated RMSNorm & Attention Sigmoid Output Gate
// ============================================================================

struct GdnGateNormParams {
    uint seq_len;
    uint n_v;
    uint dv;
    uint use_silu; // 0 = sigmoid (Qwen4), 1 = silu
    float eps;
};

kernel void qwen4_gdn_rms_norm_gated_bf16(
    device float* x              [[buffer(0)]], // [seq, n_v, dv] in-place
    device const float* z        [[buffer(1)]], // [seq, n_v, dv]
    device const ushort* weight  [[buffer(2)]], // [dv] BF16 (as-is, NOT +1)
    constant GdnGateNormParams& p [[buffer(3)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]])
{
    const uint hv = tg_id.x;
    const uint m = tg_id.y;
    if (hv >= p.n_v || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.n_v + (ulong)hv) * (ulong)p.dv;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.dv; i += 32u) {
        const float v = x[base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.dv + p.eps);

    for (uint i = simd_lane; i < p.dv; i += 32u) {
        const float normed = x[base + i] * inv_rms * bf16_to_f32(weight[i]);
        const float gv = z[base + i];
        const float act = p.use_silu ? fast_silu(gv) : fast_sigmoid(gv);
        x[base + i] = normed * act;
    }
}

kernel void qwen4_attn_sigmoid_gate(
    device float* attn_out   [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= count) return;
    attn_out[gid] *= fast_sigmoid(gate[gid]);
}

// ============================================================================
// 5. Sparse MoE Kernels (Router Top-K, Decode/Verify & Grouped Prefill)
// ============================================================================

struct MoeRouterParams {
    uint m;
    uint d;
    uint num_experts;
    uint top_k;
};

// Parallel Phase 1 of MoE Router: computes BF16 router logits `[M, num_experts]` AND
// `sh_gate_out[m] = sigmoid(dot(sh_egate_w, x[m]))` across all GPU cores using vectorized ushort4/float4!
// Grid: (ceil((num_experts + 1) / 4), M, 1), TG: (128, 1, 1).
kernel void qwen4_moe_router_proj_bf16(
    device const float* x            [[buffer(0)]], // [M, D]
    device const ushort* gate_w      [[buffer(1)]], // [num_experts, D] BF16
    device const ushort* sh_egate_w  [[buffer(2)]], // [D] BF16
    device float* router_logits      [[buffer(3)]], // [M, num_experts]
    device float* sh_gate_out        [[buffer(4)]], // [M]
    constant MoeRouterParams& p      [[buffer(5)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint m = tg_id.y;
    if (m >= p.m || row > p.num_experts) return;

    device const float* xm = x + (ulong)m * (ulong)p.d;
    device const ushort* gw = (row < p.num_experts) ? (gate_w + (ulong)row * (ulong)p.d) : sh_egate_w;

    float acc = 0.0f;
    // 32 lanes * 4 elements = 128 elements per iteration
    for (uint j = simd_lane * 4u; j < p.d; j += 128u) {
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gw + j);
        const float4 gf = float4(bf16_to_f32(gb.x), bf16_to_f32(gb.y), bf16_to_f32(gb.z), bf16_to_f32(gb.w));
        const float4 xv = *reinterpret_cast<device const float4*>(xm + j);
        acc += dot(gf, xv);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        if (row < p.num_experts) {
            router_logits[(ulong)m * (ulong)p.num_experts + (ulong)row] = acc;
        } else {
            sh_gate_out[m] = fast_sigmoid(acc);
        }
    }
}

// Parallel Phase 2 of MoE Router: 32-lane SIMD-register deterministic top-K + softmax.
// Zero local arrays, zero threadgroup memory, zero stack spills -> < 1 us per layer!
// Grid: (M, 1, 1), TG: (32, 1, 1).
kernel void qwen4_moe_router_topk_select(
    device const float* router_logits [[buffer(0)]], // [M, num_experts]
    device uint* topk_idx             [[buffer(1)]], // [M, top_k]
    device float* topk_w              [[buffer(2)]], // [M, top_k]
    constant MoeRouterParams& p       [[buffer(3)]],
    uint m                            [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]])
{
    if (m >= p.m) return;

    const uint E = p.num_experts;
    const uint K = p.top_k;
    device const float* lg = router_logits + (ulong)m * (ulong)E;

    // Load up to 256 experts across 32 lanes (8 pure scalar registers per lane -> zero spills!).
    float v0 = (simd_lane +   0u < E) ? lg[simd_lane +   0u] : -FLT_MAX;
    float v1 = (simd_lane +  32u < E) ? lg[simd_lane +  32u] : -FLT_MAX;
    float v2 = (simd_lane +  64u < E) ? lg[simd_lane +  64u] : -FLT_MAX;
    float v3 = (simd_lane +  96u < E) ? lg[simd_lane +  96u] : -FLT_MAX;
    float v4 = (simd_lane + 128u < E) ? lg[simd_lane + 128u] : -FLT_MAX;
    float v5 = (simd_lane + 160u < E) ? lg[simd_lane + 160u] : -FLT_MAX;
    float v6 = (simd_lane + 192u < E) ? lg[simd_lane + 192u] : -FLT_MAX;
    float v7 = (simd_lane + 224u < E) ? lg[simd_lane + 224u] : -FLT_MAX;

    uint my_idx = 0u;
    float my_val = -FLT_MAX;

    for (uint k = 0u; k < K; ++k) {
        float bv = v0; uint be = simd_lane +   0u;
        if (v1 > bv) { bv = v1; be = simd_lane +  32u; }
        if (v2 > bv) { bv = v2; be = simd_lane +  64u; }
        if (v3 > bv) { bv = v3; be = simd_lane +  96u; }
        if (v4 > bv) { bv = v4; be = simd_lane + 128u; }
        if (v5 > bv) { bv = v5; be = simd_lane + 160u; }
        if (v6 > bv) { bv = v6; be = simd_lane + 192u; }
        if (v7 > bv) { bv = v7; be = simd_lane + 224u; }

        const float gmax = simd_max(bv);
        const uint win_e = simd_min((bv == gmax) ? be : 0xffffffffu);

        if (win_e == simd_lane +   0u) v0 = -FLT_MAX;
        if (win_e == simd_lane +  32u) v1 = -FLT_MAX;
        if (win_e == simd_lane +  64u) v2 = -FLT_MAX;
        if (win_e == simd_lane +  96u) v3 = -FLT_MAX;
        if (win_e == simd_lane + 128u) v4 = -FLT_MAX;
        if (win_e == simd_lane + 160u) v5 = -FLT_MAX;
        if (win_e == simd_lane + 192u) v6 = -FLT_MAX;
        if (win_e == simd_lane + 224u) v7 = -FLT_MAX;

        if (simd_lane == k) {
            my_idx = win_e;
            my_val = gmax;
        }
    }

    const float max_v = simd_broadcast(my_val, 0u);
    const float ex = (simd_lane < K) ? exp(my_val - max_v) : 0.0f;
    const float sum_e = simd_sum(ex);
    if (simd_lane < K) {
        topk_idx[(ulong)m * (ulong)K + (ulong)simd_lane] = my_idx;
        topk_w[(ulong)m * (ulong)K + (ulong)simd_lane] = ex / sum_e;
    }
}

struct MoeExpertParams {
    uint m;
    uint d;
    uint moe_ff;
    uint shared_ff;
    uint top_k;
    uint num_experts;
    uint d_groups;      // d / 64
    uint ff_groups;     // moe_ff / 64
    uint sh_ff_groups;  // shared_ff / 64
    uint _pad;
};

// Decode / small-M (M <= 15) fused MoE gate + up + SiLU*up across active experts.
// Grid: (ceil(moe_ff / 4), top_k, M), TG: (128, 1, 1) -> 4 output rows per TG.
kernel void qwen4_moe_gate_up_silu_a8g64(
    device const float* x           [[buffer(0)]], // [M, D]
    device const uint* topk_idx     [[buffer(1)]], // [M, top_k]
    device const uchar* gate_w      [[buffer(2)]], // [E, moe_ff, D]
    device const ushort* gate_s     [[buffer(3)]], // [E, moe_ff, d_groups]
    device const ushort* gate_b     [[buffer(4)]], // [E, moe_ff, d_groups]
    device const uchar* up_w        [[buffer(5)]], // [E, moe_ff, D]
    device const ushort* up_s       [[buffer(6)]], // [E, moe_ff, d_groups]
    device const ushort* up_b       [[buffer(7)]], // [E, moe_ff, d_groups]
    device float* act_out           [[buffer(8)]], // [M, top_k, moe_ff]
    constant MoeExpertParams& p     [[buffer(9)]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint k_slot = tg_id.y;
    const uint m = tg_id.z;
    if (row >= p.moe_ff || k_slot >= p.top_k || m >= p.m) return;

    const uint e = topk_idx[(ulong)m * (ulong)p.top_k + (ulong)k_slot];
    const ulong global_row = (ulong)e * (ulong)p.moe_ff + (ulong)row;
    device const float* xm = x + (ulong)m * (ulong)p.d;

    device const uchar* gw_row = gate_w + global_row * (ulong)p.d;
    device const ushort* gs_row = gate_s + global_row * (ulong)p.d_groups;
    device const ushort* gb_row = gate_b + global_row * (ulong)p.d_groups;
    device const uchar* uw_row = up_w + global_row * (ulong)p.d;
    device const ushort* us_row = up_s + global_row * (ulong)p.d_groups;
    device const ushort* ub_row = up_b + global_row * (ulong)p.d_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;
    uint g = 0u;
    for (; g + 3u < p.d_groups; g += 4u) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 x0 = *reinterpret_cast<device const float4*>(xm + col);
        const float4 x1 = *reinterpret_cast<device const float4*>(xm + col + 4u);
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const float4 gw0 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col));
        const float4 gw1 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col + 4u));
        g_acc = fma(dot(gw0, x0) + dot(gw1, x1), bf16_to_f32(gs_row[cg]), fma(sx, bf16_to_f32(gb_row[cg]), g_acc));

        const float4 uw0 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col));
        const float4 uw1 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col + 4u));
        u_acc = fma(dot(uw0, x0) + dot(uw1, x1), bf16_to_f32(us_row[cg]), fma(sx, bf16_to_f32(ub_row[cg]), u_acc));
    }
    if (g + grp_off < p.d_groups) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 x0 = *reinterpret_cast<device const float4*>(xm + col);
        const float4 x1 = *reinterpret_cast<device const float4*>(xm + col + 4u);
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const float4 gw0 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col));
        const float4 gw1 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col + 4u));
        g_acc = fma(dot(gw0, x0) + dot(gw1, x1), bf16_to_f32(gs_row[cg]), fma(sx, bf16_to_f32(gb_row[cg]), g_acc));

        const float4 uw0 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col));
        const float4 uw1 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col + 4u));
        u_acc = fma(dot(uw0, x0) + dot(uw1, x1), bf16_to_f32(us_row[cg]), fma(sx, bf16_to_f32(ub_row[cg]), u_acc));
    }

    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (simd_lane == 0u) {
        act_out[((ulong)m * (ulong)p.top_k + (ulong)k_slot) * (ulong)p.moe_ff + (ulong)row] =
            fast_silu(g_acc) * u_acc;
    }
}

// Decode / small-M fused shared expert gate+up+SiLU*up.
// Grid: (ceil(shared_ff / 4), M, 1), TG: (128, 1, 1).
kernel void qwen4_shared_gate_up_silu_a8g64(
    device const float* x           [[buffer(0)]],
    device const uchar* gate_w      [[buffer(1)]],
    device const ushort* gate_s     [[buffer(2)]],
    device const ushort* gate_b     [[buffer(3)]],
    device const uchar* up_w        [[buffer(4)]],
    device const ushort* up_s       [[buffer(5)]],
    device const ushort* up_b       [[buffer(6)]],
    device float* sh_act_out        [[buffer(7)]],
    constant MoeExpertParams& p     [[buffer(8)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint m = tg_id.y;
    if (row >= p.shared_ff || m >= p.m) return;

    device const float* xm = x + (ulong)m * (ulong)p.d;
    device const uchar* gw_row = gate_w + (ulong)row * (ulong)p.d;
    device const ushort* gs_row = gate_s + (ulong)row * (ulong)p.d_groups;
    device const ushort* gb_row = gate_b + (ulong)row * (ulong)p.d_groups;
    device const uchar* uw_row = up_w + (ulong)row * (ulong)p.d;
    device const ushort* us_row = up_s + (ulong)row * (ulong)p.d_groups;
    device const ushort* ub_row = up_b + (ulong)row * (ulong)p.d_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;
    uint g = 0u;
    for (; g + 3u < p.d_groups; g += 4u) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 x0 = *reinterpret_cast<device const float4*>(xm + col);
        const float4 x1 = *reinterpret_cast<device const float4*>(xm + col + 4u);
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        const float4 gw0 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col));
        const float4 gw1 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col + 4u));
        g_acc = fma(dot(gw0, x0) + dot(gw1, x1), bf16_to_f32(gs_row[cg]), fma(sx, bf16_to_f32(gb_row[cg]), g_acc));
        const float4 uw0 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col));
        const float4 uw1 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col + 4u));
        u_acc = fma(dot(uw0, x0) + dot(uw1, x1), bf16_to_f32(us_row[cg]), fma(sx, bf16_to_f32(ub_row[cg]), u_acc));
    }
    if (g + grp_off < p.d_groups) {
        const uint cg = g + grp_off;
        const uint col = cg * 64u + col_off;
        const float4 x0 = *reinterpret_cast<device const float4*>(xm + col);
        const float4 x1 = *reinterpret_cast<device const float4*>(xm + col + 4u);
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        const float4 gw0 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col));
        const float4 gw1 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col + 4u));
        g_acc = fma(dot(gw0, x0) + dot(gw1, x1), bf16_to_f32(gs_row[cg]), fma(sx, bf16_to_f32(gb_row[cg]), g_acc));
        const float4 uw0 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col));
        const float4 uw1 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col + 4u));
        u_acc = fma(dot(uw0, x0) + dot(uw1, x1), bf16_to_f32(us_row[cg]), fma(sx, bf16_to_f32(ub_row[cg]), u_acc));
    }
    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (simd_lane == 0u) {
        sh_act_out[(ulong)m * (ulong)p.shared_ff + (ulong)row] = fast_silu(g_acc) * u_acc;
    }
}

// Decode / small-M fused MoE down + weighted reduce across all top-K experts + gated shared expert down!
// Grid: (ceil(D / 4), M, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_reduce_a8g64(
    device const float* moe_act     [[buffer(0)]], // [M, top_k, moe_ff]
    device const uint* topk_idx     [[buffer(1)]], // [M, top_k]
    device const float* topk_w      [[buffer(2)]], // [M, top_k]
    device const uchar* down_w      [[buffer(3)]], // [E, D, moe_ff]
    device const ushort* down_s     [[buffer(4)]], // [E, D, ff_groups]
    device const ushort* down_b     [[buffer(5)]], // [E, D, ff_groups]
    device const float* sh_act      [[buffer(6)]], // [M, shared_ff]
    device const float* sh_gate     [[buffer(7)]], // [M] (already sigmoid)
    device const uchar* sh_down_w   [[buffer(8)]], // [D, shared_ff]
    device const ushort* sh_down_s  [[buffer(9)]], // [D, sh_ff_groups]
    device const ushort* sh_down_b  [[buffer(10)]],// [D, sh_ff_groups]
    device float* out               [[buffer(11)]],// [M, D]
    constant MoeExpertParams& p     [[buffer(12)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint m = tg_id.y;
    if (row >= p.d || m >= p.m) return;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;
    float total_lane = 0.0f;

    // 1. Routed experts (accumulate weighted lane partials into `total_lane` -> 1 single simd_sum at the end!)
    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        const uint e = topk_idx[(ulong)m * (ulong)p.top_k + (ulong)k_slot];
        const float wt = topk_w[(ulong)m * (ulong)p.top_k + (ulong)k_slot];
        device const float* act = moe_act + ((ulong)m * (ulong)p.top_k + (ulong)k_slot) * (ulong)p.moe_ff;
        const ulong grow = (ulong)e * (ulong)p.d + (ulong)row;
        device const uchar* dw = down_w + grow * (ulong)p.moe_ff;
        device const ushort* ds = down_s + grow * (ulong)p.ff_groups;
        device const ushort* db = down_b + grow * (ulong)p.ff_groups;

        float acc = 0.0f;
        uint g = 0u;
        for (; g + 3u < p.ff_groups; g += 4u) {
            const uint cg = g + grp_off;
            const uint col = cg * 64u + col_off;
            a8g64_dot8_lane(dw + col, act + col, bf16_to_f32(ds[cg]), bf16_to_f32(db[cg]), acc);
        }
        if (g + grp_off < p.ff_groups) {
            const uint cg = g + grp_off;
            const uint col = cg * 64u + col_off;
            a8g64_dot8_lane(dw + col, act + col, bf16_to_f32(ds[cg]), bf16_to_f32(db[cg]), acc);
        }
        total_lane = fma(wt, acc, total_lane);
    }

    // 2. Shared expert
    {
        device const float* act = sh_act + (ulong)m * (ulong)p.shared_ff;
        device const uchar* dw = sh_down_w + (ulong)row * (ulong)p.shared_ff;
        device const ushort* ds = sh_down_s + (ulong)row * (ulong)p.sh_ff_groups;
        device const ushort* db = sh_down_b + (ulong)row * (ulong)p.sh_ff_groups;
        float acc = 0.0f;
        uint g = 0u;
        for (; g + 3u < p.sh_ff_groups; g += 4u) {
            const uint cg = g + grp_off;
            const uint col = cg * 64u + col_off;
            a8g64_dot8_lane(dw + col, act + col, bf16_to_f32(ds[cg]), bf16_to_f32(db[cg]), acc);
        }
        if (g + grp_off < p.sh_ff_groups) {
            const uint cg = g + grp_off;
            const uint col = cg * 64u + col_off;
            a8g64_dot8_lane(dw + col, act + col, bf16_to_f32(ds[cg]), bf16_to_f32(db[cg]), acc);
        }
        total_lane = fma(sh_gate[m], acc, total_lane);
    }

    const float total = simd_sum(total_lane);
    if (simd_lane == 0u) {
        out[(ulong)m * (ulong)p.d + (ulong)row] = total;
    }
}

// Fused M = 1 MoE down + weighted reduce + shared expert down + HyperConnection residual inject!
// Eliminates `sub_out` write/read + 40 `hc_inject` dispatches & barriers per token!
kernel void qwen4_moe_down_inject_a8g64(
    device const float* moe_act     [[buffer(0)]], // [top_k, moe_ff]
    device const uint* topk_idx     [[buffer(1)]], // [top_k]
    device const float* topk_w      [[buffer(2)]], // [top_k]
    device const uchar* down_w      [[buffer(3)]], // [E, D, moe_ff]
    device const ushort* down_s     [[buffer(4)]], // [E, D, ff_groups]
    device const ushort* down_b     [[buffer(5)]], // [E, D, ff_groups]
    device const float* sh_act      [[buffer(6)]], // [shared_ff]
    device const float* sh_gate     [[buffer(7)]], // [1]
    device const uchar* sh_down_w   [[buffer(8)]], // [D, shared_ff]
    device const ushort* sh_down_s  [[buffer(9)]], // [D, sh_ff_groups]
    device const ushort* sh_down_b  [[buffer(10)]],// [D, sh_ff_groups]
    device const float* hc_inject   [[buffer(11)]],// [hc_count]
    device float* hyper             [[buffer(12)]],// [hc_count, D] in-place
    constant MoeExpertParams& p     [[buffer(13)]],// p._pad holds hc_count!
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.d) return;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;
    float total_lane = 0.0f;

    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        const uint e = topk_idx[k_slot];
        const float wt = topk_w[k_slot];
        device const float* act = moe_act + (ulong)k_slot * (ulong)p.moe_ff;
        const ulong grow = (ulong)e * (ulong)p.d + (ulong)row;
        device const uchar* dw = down_w + grow * (ulong)p.moe_ff;
        device const ushort* ds = down_s + grow * (ulong)p.ff_groups;
        device const ushort* db = down_b + grow * (ulong)p.ff_groups;

        float acc = 0.0f;
        uint g = 0u;
        for (; g + 3u < p.ff_groups; g += 4u) {
            const uint cg = g + grp_off;
            const uint col = cg * 64u + col_off;
            a8g64_dot8_lane(dw + col, act + col, bf16_to_f32(ds[cg]), bf16_to_f32(db[cg]), acc);
        }
        if (g + grp_off < p.ff_groups) {
            const uint cg = g + grp_off;
            const uint col = cg * 64u + col_off;
            a8g64_dot8_lane(dw + col, act + col, bf16_to_f32(ds[cg]), bf16_to_f32(db[cg]), acc);
        }
        total_lane = fma(wt, acc, total_lane);
    }

    {
        device const uchar* dw = sh_down_w + (ulong)row * (ulong)p.shared_ff;
        device const ushort* ds = sh_down_s + (ulong)row * (ulong)p.sh_ff_groups;
        device const ushort* db = sh_down_b + (ulong)row * (ulong)p.sh_ff_groups;
        float acc = 0.0f;
        uint g = 0u;
        for (; g + 3u < p.sh_ff_groups; g += 4u) {
            const uint cg = g + grp_off;
            const uint col = cg * 64u + col_off;
            a8g64_dot8_lane(dw + col, sh_act + col, bf16_to_f32(ds[cg]), bf16_to_f32(db[cg]), acc);
        }
        if (g + grp_off < p.sh_ff_groups) {
            const uint cg = g + grp_off;
            const uint col = cg * 64u + col_off;
            a8g64_dot8_lane(dw + col, sh_act + col, bf16_to_f32(ds[cg]), bf16_to_f32(db[cg]), acc);
        }
        total_lane = fma(sh_gate[0], acc, total_lane);
    }

    const float total = simd_sum(total_lane);
    if (simd_lane == 0u) {
        const uint hc_count = p._pad;
        for (uint c = 0u; c < hc_count; ++c) {
            hyper[(ulong)c * (ulong)p.d + (ulong)row] += hc_inject[c] * total;
        }
    }
}

// ============================================================================
// 5b. Batched Prefill Grouped MoE (Bucket Sort -> 8x Weight Reuse per Expert!)
// ============================================================================

// Single-threadgroup counting sort of `M * top_k` assignments into `num_experts` buckets.
kernel void qwen4_moe_bucket_sort(
    device const uint* topk_idx  [[buffer(0)]], // [M * top_k]
    device uint* exp_offsets     [[buffer(1)]], // [num_experts + 1]
    device uint* sorted_slots    [[buffer(2)]], // [M * top_k] = (m * top_k + k_slot)
    device uint* slot_to_sorted  [[buffer(3)]], // [M * top_k] inverse map for deterministic reduce
    constant MoeRouterParams& p  [[buffer(4)]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[512];
    threadgroup uint cursors[512];
    const uint total = p.m * p.top_k;

    if (tid < p.num_experts) counts[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint i = 0u; i < total; ++i) {
            counts[topk_idx[i]] += 1u;
        }
        uint running = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            exp_offsets[e] = running;
            cursors[e] = running;
            running += counts[e];
        }
        exp_offsets[p.num_experts] = running;
        for (uint i = 0u; i < total; ++i) {
            const uint e = topk_idx[i];
            const uint dst = cursors[e]++;
            sorted_slots[dst] = i;
            slot_to_sorted[i] = dst;
        }
    }
}

// Grouped gate+up+SiLU*up: each active expert reads weights ONCE per 8-token chunk!
// Grid: (ceil(moe_ff / 4), num_experts, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_gate_up_silu_a8g64(
    device const float* x           [[buffer(0)]], // [M, D]
    device const uint* exp_offsets  [[buffer(1)]], // [E + 1]
    device const uint* sorted_slots [[buffer(2)]], // [M * top_k]
    device const uchar* gate_w      [[buffer(3)]],
    device const ushort* gate_s     [[buffer(4)]],
    device const ushort* gate_b     [[buffer(5)]],
    device const uchar* up_w        [[buffer(6)]],
    device const ushort* up_s       [[buffer(7)]],
    device const ushort* up_b       [[buffer(8)]],
    device float* sorted_act        [[buffer(9)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p     [[buffer(10)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint e = tg_id.y;
    if (row >= p.moe_ff || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const ulong grow = (ulong)e * (ulong)p.moe_ff + (ulong)row;
    device const uchar* gw_row = gate_w + grow * (ulong)p.d;
    device const ushort* gs_row = gate_s + grow * (ulong)p.d_groups;
    device const ushort* gb_row = gate_b + grow * (ulong)p.d_groups;
    device const uchar* uw_row = up_w + grow * (ulong)p.d;
    device const ushort* us_row = up_s + grow * (ulong)p.d_groups;
    device const ushort* ub_row = up_b + grow * (ulong)p.d_groups;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    // 8-token register-only chunks (zero dynamically-indexed arrays -> 2x less expert weight reads!)
    for (uint pos = start; pos < end; pos += 8u) {
        const uint cnt = min(8u, end - pos);
        const uint t0 = sorted_slots[pos] / p.top_k;
        const uint t1 = (cnt > 1u) ? (sorted_slots[pos + 1u] / p.top_k) : t0;
        const uint t2 = (cnt > 2u) ? (sorted_slots[pos + 2u] / p.top_k) : t0;
        const uint t3 = (cnt > 3u) ? (sorted_slots[pos + 3u] / p.top_k) : t0;
        const uint t4 = (cnt > 4u) ? (sorted_slots[pos + 4u] / p.top_k) : t0;
        const uint t5 = (cnt > 5u) ? (sorted_slots[pos + 5u] / p.top_k) : t0;
        const uint t6 = (cnt > 6u) ? (sorted_slots[pos + 6u] / p.top_k) : t0;
        const uint t7 = (cnt > 7u) ? (sorted_slots[pos + 7u] / p.top_k) : t0;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

        for (uint g = 0u; g < p.d_groups; g += 4u) {
            const uint cg = g + grp_off;
            if (cg >= p.d_groups) break;
            const uint col = cg * 64u + col_off;
            const float4 gw0 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col));
            const float4 gw1 = float4(*reinterpret_cast<device const uchar4*>(gw_row + col + 4u));
            const float gs = bf16_to_f32(gs_row[cg]);
            const float gb = bf16_to_f32(gb_row[cg]);
            const float4 uw0 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col));
            const float4 uw1 = float4(*reinterpret_cast<device const uchar4*>(uw_row + col + 4u));
            const float us = bf16_to_f32(us_row[cg]);
            const float ub = bf16_to_f32(ub_row[cg]);

#define ACC_GU(COND, TOK, GA, UA) \
            if (COND) { \
                device const float* xp = x + (ulong)(TOK) * (ulong)p.d + col; \
                const float4 x0 = *reinterpret_cast<device const float4*>(xp); \
                const float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u); \
                const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w); \
                GA = fma(dot(gw0, x0) + dot(gw1, x1), gs, fma(sx, gb, GA)); \
                UA = fma(dot(uw0, x0) + dot(uw1, x1), us, fma(sx, ub, UA)); \
            }
            ACC_GU(true, t0, g0, u0);
            ACC_GU(cnt > 1u, t1, g1, u1);
            ACC_GU(cnt > 2u, t2, g2, u2);
            ACC_GU(cnt > 3u, t3, g3, u3);
            ACC_GU(cnt > 4u, t4, g4, u4);
            ACC_GU(cnt > 5u, t5, g5, u5);
            ACC_GU(cnt > 6u, t6, g6, u6);
            ACC_GU(cnt > 7u, t7, g7, u7);
#undef ACC_GU
        }

#define STORE_GU(COND, OFF, GA, UA) \
        if (COND) { \
            const float gv = simd_sum(GA); \
            const float uv = simd_sum(UA); \
            if (simd_lane == 0u) sorted_act[(ulong)(pos + OFF) * (ulong)p.moe_ff + (ulong)row] = fast_silu(gv) * uv; \
        }
        STORE_GU(true, 0u, g0, u0);
        STORE_GU(cnt > 1u, 1u, g1, u1);
        STORE_GU(cnt > 2u, 2u, g2, u2);
        STORE_GU(cnt > 3u, 3u, g3, u3);
        STORE_GU(cnt > 4u, 4u, g4, u4);
        STORE_GU(cnt > 5u, 5u, g5, u5);
        STORE_GU(cnt > 6u, 6u, g6, u6);
        STORE_GU(cnt > 7u, 7u, g7, u7);
#undef STORE_GU
    }
}

// Grouped down_proj: reads expert down weights ONCE per 8-token chunk!
// Grid: (ceil(D / 4), num_experts, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_down_a8g64(
    device const float* sorted_act  [[buffer(0)]], // [M * top_k, moe_ff]
    device const uint* exp_offsets  [[buffer(1)]], // [E + 1]
    device const uchar* down_w      [[buffer(2)]],
    device const ushort* down_s     [[buffer(3)]],
    device const ushort* down_b     [[buffer(4)]],
    device float* sorted_down       [[buffer(5)]], // [M * top_k, D]
    constant MoeExpertParams& p     [[buffer(6)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint e = tg_id.y;
    if (row >= p.d || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const ulong grow = (ulong)e * (ulong)p.d + (ulong)row;
    device const uchar* dw_row = down_w + grow * (ulong)p.moe_ff;
    device const ushort* ds_row = down_s + grow * (ulong)p.ff_groups;
    device const ushort* db_row = down_b + grow * (ulong)p.ff_groups;

    const uint lane_in_grp = simd_lane & 7u;
    const uint grp_off = simd_lane >> 3;
    const uint col_off = lane_in_grp * 8u;

    for (uint pos = start; pos < end; pos += 8u) {
        const uint cnt = min(8u, end - pos);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint g = 0u; g < p.ff_groups; g += 4u) {
            const uint cg = g + grp_off;
            if (cg >= p.ff_groups) break;
            const uint col = cg * 64u + col_off;
            const float4 dw0 = float4(*reinterpret_cast<device const uchar4*>(dw_row + col));
            const float4 dw1 = float4(*reinterpret_cast<device const uchar4*>(dw_row + col + 4u));
            const float ds = bf16_to_f32(ds_row[cg]);
            const float db = bf16_to_f32(db_row[cg]);

#define ACC_DN(COND, OFF, AV) \
            if (COND) { \
                device const float* ap = sorted_act + (ulong)(pos + OFF) * (ulong)p.moe_ff + col; \
                const float4 v0 = *reinterpret_cast<device const float4*>(ap); \
                const float4 v1 = *reinterpret_cast<device const float4*>(ap + 4u); \
                const float sa = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w); \
                AV = fma(dot(dw0, v0) + dot(dw1, v1), ds, fma(sa, db, AV)); \
            }
            ACC_DN(true, 0u, a0);
            ACC_DN(cnt > 1u, 1u, a1);
            ACC_DN(cnt > 2u, 2u, a2);
            ACC_DN(cnt > 3u, 3u, a3);
            ACC_DN(cnt > 4u, 4u, a4);
            ACC_DN(cnt > 5u, 5u, a5);
            ACC_DN(cnt > 6u, 6u, a6);
            ACC_DN(cnt > 7u, 7u, a7);
#undef ACC_DN
        }

#define STORE_DN(COND, OFF, AV) \
        if (COND) { \
            const float v = simd_sum(AV); \
            if (simd_lane == 0u) sorted_down[(ulong)(pos + OFF) * (ulong)p.d + (ulong)row] = v; \
        }
        STORE_DN(true, 0u, a0);
        STORE_DN(cnt > 1u, 1u, a1);
        STORE_DN(cnt > 2u, 2u, a2);
        STORE_DN(cnt > 3u, 3u, a3);
        STORE_DN(cnt > 4u, 4u, a4);
        STORE_DN(cnt > 5u, 5u, a5);
        STORE_DN(cnt > 6u, 6u, a6);
        STORE_DN(cnt > 7u, 7u, a7);
#undef STORE_DN
    }
}

// Deterministic gather-reduce of `sorted_down` weighted by `topk_w` + `sh_gate * sh_down_out`.
#if QWEN4_HAS_MPP_NAX
struct MoeNaxShared {
    half a_tile[16][64];
    half b_tile[64][64];
    uint tok_ids[16];
};

// M5+ NAX Grouped MoE gate+up+SiLU*up (BM=16, BN=64, BK=64): processes 16 tokens per expert weight read!
// Grid: (ceil(moe_ff / 64), num_experts, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_gate_up_silu_nax(
    device const float* x           [[buffer(0)]],
    device const uint* exp_offsets  [[buffer(1)]],
    device const uint* sorted_slots [[buffer(2)]],
    device const uchar* gate_w      [[buffer(3)]],
    device const ushort* gate_s     [[buffer(4)]],
    device const ushort* gate_b     [[buffer(5)]],
    device const uchar* up_w        [[buffer(6)]],
    device const ushort* up_s       [[buffer(7)]],
    device const ushort* up_b       [[buffer(8)]],
    device float* sorted_act        [[buffer(9)]],
    constant MoeExpertParams& p     [[buffer(10)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tg_id.x * 64u;
    const uint e = tg_id.y;
    if (n0 >= p.moe_ff || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    threadgroup MoeNaxShared sh;
    const uint tid = simd_id * 32u + simd_lane; // 0..127
    const uint G = p.d_groups;
    const ulong exp_row_base = (ulong)e * (ulong)p.moe_ff;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.a_tile[0][0], dextents<int32_t, 2>(64, 16));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.b_tile[0][0], dextents<int32_t, 2>(64, 64));

    for (uint pos = start; pos < end; pos += 16u) {
        const uint cnt = min(16u, end - pos);
        if (tid < cnt) sh.tok_ids[tid] = sorted_slots[pos + tid] / p.top_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        auto cUp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                cGate[i] = 0.0f;
                cUp[i] = 0.0f;
            }
        }

        for (uint g = 0u; g < G; ++g) {
            const uint k0 = g * 64u;
            // Load A[16, 64]: 128 threads * 2 passes * 4 floats = 1024 floats
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint r = pass * 8u + (tid >> 4);
                const uint c4 = (tid & 15u) * 4u;
                if (r < cnt) {
                    const float4 xv = *reinterpret_cast<device const float4*>(x + (ulong)sh.tok_ids[r] * (ulong)p.d + (ulong)(k0 + c4));
                    *reinterpret_cast<threadgroup half4*>(&sh.a_tile[r][c4]) = half4(xv);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sh.a_tile[r][c4]) = half4(0.0h);
                }
            }
            // Dequantize Gate B[64, 64]
            for (uint pass = 0u; pass < 8u; ++pass) {
                const uint r = pass * 8u + (tid >> 4);
                const uint c4 = (tid & 15u) * 4u;
                const uint gn = n0 + r;
                if (gn < p.moe_ff) {
                    const ulong grow = exp_row_base + (ulong)gn;
                    const uchar4 wv = *reinterpret_cast<device const uchar4*>(gate_w + grow * (ulong)p.d + (ulong)(k0 + c4));
                    const float s = bf16_to_f32(gate_s[grow * (ulong)G + (ulong)g]);
                    const float b = bf16_to_f32(gate_b[grow * (ulong)G + (ulong)g]);
                    *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(float4(wv) * s + b);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cGate);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Dequantize Up B[64, 64]
            for (uint pass = 0u; pass < 8u; ++pass) {
                const uint r = pass * 8u + (tid >> 4);
                const uint c4 = (tid & 15u) * 4u;
                const uint gn = n0 + r;
                if (gn < p.moe_ff) {
                    const ulong grow = exp_row_base + (ulong)gn;
                    const uchar4 wv = *reinterpret_cast<device const uchar4*>(up_w + grow * (ulong)p.d + (ulong)(k0 + c4));
                    const float s = bf16_to_f32(up_s[grow * (ulong)G + (ulong)g]);
                    const float b = bf16_to_f32(up_b[grow * (ulong)G + (ulong)g]);
                    *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(float4(wv) * s + b);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cUp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                auto idx = cGate.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint c = (uint)idx[0];
                if (r < cnt && n0 + c < p.moe_ff) {
                    sorted_act[(ulong)(pos + r) * (ulong)p.moe_ff + (ulong)(n0 + c)] = fast_silu(cGate[i]) * cUp[i];
                }
            }
        }
    }
}

// M5+ NAX Grouped MoE down_proj (BM=16, BN=64, BK=64): processes 16 tokens per expert weight read!
// Grid: (ceil(D / 64), num_experts, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_down_nax(
    device const float* sorted_act  [[buffer(0)]],
    device const uint* exp_offsets  [[buffer(1)]],
    device const uchar* down_w      [[buffer(2)]],
    device const ushort* down_s     [[buffer(3)]],
    device const ushort* down_b     [[buffer(4)]],
    device float* sorted_down       [[buffer(5)]],
    constant MoeExpertParams& p     [[buffer(6)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tg_id.x * 64u;
    const uint e = tg_id.y;
    if (n0 >= p.d || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    threadgroup MoeNaxShared sh;
    const uint tid = simd_id * 32u + simd_lane;
    const uint G = p.ff_groups;
    const ulong exp_row_base = (ulong)e * (ulong)p.d;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.a_tile[0][0], dextents<int32_t, 2>(64, 16));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.b_tile[0][0], dextents<int32_t, 2>(64, 64));

    for (uint pos = start; pos < end; pos += 16u) {
        const uint cnt = min(16u, end - pos);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint g = 0u; g < G; ++g) {
            const uint k0 = g * 64u;
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint r = pass * 8u + (tid >> 4);
                const uint c4 = (tid & 15u) * 4u;
                if (r < cnt) {
                    const float4 av = *reinterpret_cast<device const float4*>(sorted_act + (ulong)(pos + r) * (ulong)p.moe_ff + (ulong)(k0 + c4));
                    *reinterpret_cast<threadgroup half4*>(&sh.a_tile[r][c4]) = half4(av);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sh.a_tile[r][c4]) = half4(0.0h);
                }
            }
            for (uint pass = 0u; pass < 8u; ++pass) {
                const uint r = pass * 8u + (tid >> 4);
                const uint c4 = (tid & 15u) * 4u;
                const uint gn = n0 + r;
                if (gn < p.d) {
                    const ulong grow = exp_row_base + (ulong)gn;
                    const uchar4 wv = *reinterpret_cast<device const uchar4*>(down_w + grow * (ulong)p.moe_ff + (ulong)(k0 + c4));
                    const float s = bf16_to_f32(down_s[grow * (ulong)G + (ulong)g]);
                    const float b = bf16_to_f32(down_b[grow * (ulong)G + (ulong)g]);
                    *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(float4(wv) * s + b);
                } else {
                    *reinterpret_cast<threadgroup half4*>(&sh.b_tile[r][c4]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint c = (uint)idx[0];
                if (r < cnt && n0 + c < p.d) {
                    sorted_down[(ulong)(pos + r) * (ulong)p.d + (ulong)(n0 + c)] = cT[i];
                }
            }
        }
    }
}
#endif

// Deterministic gather-reduce of `sorted_down` weighted by `topk_w` + `sh_gate * sh_down_out`.
kernel void qwen4_moe_gather_reduce(
    device const float* sorted_down   [[buffer(0)]], // [M * top_k, D]
    device const uint* slot_to_sorted [[buffer(1)]], // [M * top_k]
    device const float* topk_w        [[buffer(2)]], // [M, top_k]
    device const float* sh_down_out   [[buffer(3)]], // [M, D]
    device const float* sh_gate       [[buffer(4)]], // [M]
    device float* out                 [[buffer(5)]], // [M, D]
    constant MoeExpertParams& p       [[buffer(6)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.m) return;

    float acc = sh_gate[m] * sh_down_out[(ulong)m * (ulong)p.d + (ulong)col];
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint slot = m * p.top_k + k;
        const uint s_pos = slot_to_sorted[slot];
        acc += topk_w[slot] * sorted_down[(ulong)s_pos * (ulong)p.d + (ulong)col];
    }
    out[(ulong)m * (ulong)p.d + (ulong)col] = acc;
}

// ============================================================================
// 6. QSA (Qwen Sparse Attention) Prep, Indexer & Sparse SDPA Kernels
// ============================================================================

struct QsaPrepParams {
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float rope_theta;
    float eps;
};

// Splits `q_gate [M, n_heads, 2*hd]` -> `q [M, n_heads, hd]` (RMSNorm + Partial RoPE) and `gate [M, n_heads, hd]`.
kernel void qwen4_qsa_prep_q_bf16(
    device const float* q_gate  [[buffer(0)]],
    device const ushort* q_norm [[buffer(1)]],
    device float* q_out         [[buffer(2)]],
    device float* gate_out      [[buffer(3)]],
    constant QsaPrepParams& p   [[buffer(4)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h >= p.n_heads || m >= p.seq_len) return;

    const ulong src_base = ((ulong)m * (ulong)p.n_heads + (ulong)h) * (ulong)(2u * p.head_dim);
    const ulong dst_base = ((ulong)m * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;

    float sq = 0.0f;
    for (uint i = simd_lane; i < p.head_dim; i += 32u) {
        const float qv = q_gate[src_base + i];
        sq += qv * qv;
        gate_out[dst_base + i] = q_gate[src_base + p.head_dim + i];
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const float pos_f = (float)(p.pos_offset + m);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = q_gate[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
        const float x1 = q_gate[src_base + half_r + i] * inv_rms * bf16_to_f32(q_norm[half_r + i]);
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = pos_f * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        q_out[dst_base + i] = x0 * c - x1 * s;
        q_out[dst_base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.head_dim; i += 32u) {
        q_out[dst_base + i] = q_gate[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
    }
}

// Applies k_norm (BF16) + Partial RoPE to `k [M, n_kv_heads, hd]` in-place.
kernel void qwen4_qsa_prep_k_bf16(
    device float* k             [[buffer(0)]],
    device const ushort* k_norm [[buffer(1)]],
    constant QsaPrepParams& p   [[buffer(2)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h >= p.n_kv_heads || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.head_dim; i += 32u) {
        const float kv = k[base + i];
        sq += kv * kv;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const float pos_f = (float)(p.pos_offset + m);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = k[base + i] * inv_rms * bf16_to_f32(k_norm[i]);
        const float x1 = k[base + half_r + i] * inv_rms * bf16_to_f32(k_norm[half_r + i]);
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = pos_f * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        k[base + i] = x0 * c - x1 * s;
        k[base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.head_dim; i += 32u) {
        k[base + i] = k[base + i] * inv_rms * bf16_to_f32(k_norm[i]);
    }
}

struct QsaIndexerParams {
    uint seq_len;
    uint idx_n_heads;    // 4
    uint idx_head_dim;   // 128
    uint rotary_dim;     // 64
    uint compress_ratio; // 4
    uint block_topk;     // 512
    uint pos_offset;
    uint kv_len;
    uint first_blk;
    uint num_new_blks;
    float rope_theta;
    float eps;
};

// Copies raw indexer K from `idx_qk [M, (idx_n_heads + 1) * idx_hd]` into `raw_k_cache[pos_offset..]`
// and prepares `iq_out [M, idx_n_heads, idx_hd]` (q_layernorm + partial RoPE).
kernel void qwen4_qsa_indexer_prep(
    device const float* idx_qk  [[buffer(0)]],
    device const ushort* q_norm [[buffer(1)]],
    device float* iq_out        [[buffer(2)]],
    device half* raw_k_cache    [[buffer(3)]], // [max_seq, idx_hd]
    constant QsaIndexerParams& p [[buffer(4)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x; // 0..idx_n_heads (last = raw_k copy)
    const uint m = tg_id.y;
    if (h > p.idx_n_heads || m >= p.seq_len) return;

    const uint stride = (p.idx_n_heads + 1u) * p.idx_head_dim;
    const ulong src_base = (ulong)m * (ulong)stride + (ulong)h * (ulong)p.idx_head_dim;

    if (h == p.idx_n_heads) {
        const ulong dst_base = (ulong)(p.pos_offset + m) * (ulong)p.idx_head_dim;
        for (uint i = simd_lane; i < p.idx_head_dim; i += 32u) {
            raw_k_cache[dst_base + i] = half(idx_qk[src_base + i]);
        }
        return;
    }

    const ulong dst_base = ((ulong)m * (ulong)p.idx_n_heads + (ulong)h) * (ulong)p.idx_head_dim;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.idx_head_dim; i += 32u) {
        const float v = idx_qk[src_base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.idx_head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const float pos_f = (float)(p.pos_offset + m);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = idx_qk[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
        const float x1 = idx_qk[src_base + half_r + i] * inv_rms * bf16_to_f32(q_norm[half_r + i]);
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = pos_f * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        iq_out[dst_base + i] = x0 * c - x1 * s;
        iq_out[dst_base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.idx_head_dim; i += 32u) {
        iq_out[dst_base + i] = idx_qk[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
    }
}

// Pools newly completed `r`-token blocks from `raw_k_cache` -> `k_layernorm` -> partial RoPE at `blk * r` -> `block_k_cache`.
kernel void qwen4_qsa_update_block_keys(
    device const half* raw_k_cache [[buffer(0)]],
    device const ushort* k_norm    [[buffer(1)]],
    device half* block_k_cache     [[buffer(2)]], // [max_blocks, idx_hd]
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint bi                        [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    if (bi >= p.num_new_blks) return;
    const uint blk = p.first_blk + bi;
    const uint r = p.compress_ratio;
    const uint hd = p.idx_head_dim;
    const float inv_r = 1.0f / (float)r;

    float pooled[8]; // hd <= 256 -> at most 8 elems/lane
    float sq = 0.0f;
    uint k_idx = 0u;
    for (uint i = simd_lane; i < hd; i += 32u) {
        float acc = 0.0f;
        for (uint t = 0u; t < r; ++t) {
            acc += float(raw_k_cache[(ulong)(blk * r + t) * (ulong)hd + (ulong)i]);
        }
        const float m_val = acc * inv_r;
        pooled[k_idx++] = m_val;
        sq += m_val * m_val;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)hd + p.eps);

    // Store normed values to threadgroup for half-split RoPE pairing
    threadgroup float s_norm[256];
    k_idx = 0u;
    for (uint i = simd_lane; i < hd; i += 32u) {
        s_norm[i] = pooled[k_idx++] * inv_rms * bf16_to_f32(k_norm[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rotary_dim >> 1;
    const float pos_f = (float)(blk * r);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;
    const ulong dst_base = (ulong)blk * (ulong)hd;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = s_norm[i];
        const float x1 = s_norm[half_r + i];
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = pos_f * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        block_k_cache[dst_base + i] = half(x0 * c - x1 * s);
        block_k_cache[dst_base + half_r + i] = half(x0 * s + x1 * c);
    }
    for (uint i = p.rotary_dim + simd_lane; i < hd; i += 32u) {
        block_k_cache[dst_base + i] = half(s_norm[i]);
    }
}

// Scores all complete blocks `0 .. n_complete - 1` for each query `m`:
//   score[m, b] = sum_{h=0..idx_n_heads-1} max(0, dot(iq[m, h], block_k[b])) / sqrt(idx_hd).
// Grid: (ceil(max_complete / 4), M, 1), TG: (128, 1, 1).
kernel void qwen4_qsa_score_blocks(
    device const float* iq         [[buffer(0)]], // [M, idx_n_heads, idx_hd]
    device const half* block_k     [[buffer(1)]], // [max_blocks, idx_hd]
    device float* scores           [[buffer(2)]], // [M, max_complete]
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint blk = tg_id.x * 4u + simd_id;
    const uint m = tg_id.y;
    const uint max_complete = p.kv_len / p.compress_ratio;
    if (blk >= max_complete || m >= p.seq_len) return;

    const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
    if (blk >= n_complete) {
        if (simd_lane == 0u) scores[(ulong)m * (ulong)max_complete + (ulong)blk] = -FLT_MAX;
        return;
    }

    const uint hd = p.idx_head_dim;
    device const half* bk = block_k + (ulong)blk * (ulong)hd;
    float total = 0.0f;
    for (uint h = 0u; h < p.idx_n_heads; ++h) {
        device const float* qh = iq + ((ulong)m * (ulong)p.idx_n_heads + (ulong)h) * (ulong)hd;
        float dot_h = 0.0f;
        for (uint i = simd_lane; i < hd; i += 32u) {
            dot_h += qh[i] * float(bk[i]);
        }
        dot_h = simd_sum(dot_h);
        if (dot_h > 0.0f) total += dot_h;
    }
    if (simd_lane == 0u) {
        scores[(ulong)m * (ulong)max_complete + (ulong)blk] = total * rsqrt((float)hd);
    }
}

// Exact top-K selection over `scores[m, 0..n_complete-1]` + always appends query's own partial block `n_complete`.
// Uses 256-bin radix histogram on float order-preserving u32 keys (2 passes: high 8 bits + mid 8 bits -> exact threshold!)
// so it runs in O(n_complete) across 256 threads in < 50 us even at 256K context (65,536 blocks)!
kernel void qwen4_qsa_select_topk(
    device const float* scores   [[buffer(0)]], // [M, max_complete]
    device uint* sel_blocks      [[buffer(1)]], // [M, block_topk + 1]
    device uint* num_selected    [[buffer(2)]], // [M]
    constant QsaIndexerParams& p [[buffer(3)]],
    uint m                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    if (m >= p.seq_len) return;

    const uint max_complete = p.kv_len / p.compress_ratio;
    const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
    const uint K = p.block_topk;
    const uint max_out = K + 1u;
    device uint* out_b = sel_blocks + (ulong)m * (ulong)max_out;

    if (n_complete <= K) {
        for (uint b = tid; b < n_complete; b += 256u) {
            out_b[b] = b;
        }
        if (tid == 0u) {
            out_b[n_complete] = n_complete; // partial block
            num_selected[m] = n_complete + 1u;
        }
        return;
    }

    device const float* sc = scores + (ulong)m * (ulong)max_complete;
    threadgroup atomic_uint hist[256];
    threadgroup uint target_prefix;
    threadgroup uint need_in_bucket;
    threadgroup atomic_uint write_cnt;
    threadgroup atomic_uint eq_cnt;

    // 4-pass 8-bit MSB radix threshold finder (exact down to the last ULP of FP32!)
    uint prefix_val = 0u;
    uint remaining_k = K;

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < n_complete; b += 256u) {
            const float f = sc[b];
            const uint bits = as_type<uint>(f);
            const uint ord = ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
            if ((ord & mask) == prefix_val) {
                const uint bin = (ord >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = remaining_k;
            uint chosen_bin = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (c >= rem) {
                    chosen_bin = (uint)bin;
                    break;
                }
                rem -= c;
            }
            target_prefix = prefix_val | (chosen_bin << shift);
            need_in_bucket = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val = target_prefix;
        remaining_k = need_in_bucket;
    }

    // Now `prefix_val` is the exact order-preserving u32 threshold of the K-th largest score,
    // and `remaining_k` is how many ties equal to `prefix_val` we should accept!
    if (tid == 0u) {
        atomic_store_explicit(&write_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < n_complete; b += 256u) {
        const uint bits = as_type<uint>(sc[b]);
        const uint ord = ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
        if (ord > prefix_val) {
            const uint dst = atomic_fetch_add_explicit(&write_cnt, 1u, memory_order_relaxed);
            if (dst < K) out_b[dst] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fill exact tie slots deterministically from lowest block index
    if (tid == 0u) {
        uint cur = atomic_load_explicit(&write_cnt, memory_order_relaxed);
        for (uint b = 0u; b < n_complete && cur < K; ++b) {
            const uint bits = as_type<uint>(sc[b]);
            const uint ord = ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
            if (ord == prefix_val) {
                out_b[cur++] = b;
            }
        }
        out_b[cur] = n_complete; // append query's own partial block
        num_selected[m] = cur + 1u;
    }
}

// Sparse SDPA over QSA-selected `compress_ratio`-token blocks (`KV_FMT: 0 = F32, 1 = I8`).
// Split-K across `num_splits` threadgroups per `(head, q_idx)` (reuses `qwen38`'s splitk merge!).
struct QsaSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_pos_offset;
    uint compress_ratio; // 4
    uint max_seq;
    uint max_selected;   // block_topk + 1 = 513
    uint num_splits;
    float scale;
    uint _pad;
};

struct QsaSplitkShared {
    float tg_max[8];
    float tg_sum[8];
    float tg_factor[8];
    float tg_acc[8][32];
};

template <int KV_FMT>
static inline void qwen4_qsa_sdpa_splitk_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device const uint* sel_blocks,
    device const uint* num_selected,
    device float* partial_out,
    device float* partial_ml,
    constant QsaSdpaParams& p,
    threadgroup QsaSplitkShared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups)
{
    const uint head = tg_id.x;
    const uint split_id = tg_id.y;
    const uint q_idx = tg_id.z;
    if (head >= p.n_heads || split_id >= p.num_splits || q_idx >= p.q_len) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + q_idx + 1u);
    const uint n_sel = num_selected[q_idx];
    device const uint* sel_ptr = sel_blocks + (ulong)q_idx * (ulong)p.max_selected;

    const uint blk_per_split = (n_sel + p.num_splits - 1u) / p.num_splits;
    const uint sb_begin = split_id * blk_per_split;
    const uint sb_end = min(n_sel, sb_begin + blk_per_split);

    const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)head;
    const ulong part_slot = slot_idx * (ulong)p.num_splits + (ulong)split_id;
    const ulong part_out_base = part_slot * (ulong)p.head_dim;

    if (sb_begin >= sb_end) {
        if (simd_id == 0u && simd_lane == 0u) {
            partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = 0.0f;
        }
        const uint lid = simd_id * 32u + simd_lane;
        for (uint d = lid; d < p.head_dim; d += simd_groups * 32u) {
            partial_out[part_out_base + d] = 0.0f;
        }
        return;
    }

    const ulong q_base = slot_idx * (ulong)p.head_dim;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;
    const uint num_chunks = (p.head_dim + 31u) >> 5;

    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < p.head_dim) ? (q[q_base + d] * p.scale) : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -FLT_MAX;
    float sg_sum = 0.0f;
    bool sg_active = false;

    const uint r = p.compress_ratio;
    for (uint sb = sb_begin; sb < sb_end; ++sb) {
        const uint blk = sel_ptr[sb];
        const uint blk_start = blk * r;
        if (blk_start >= valid_kv) continue;
        const uint blk_end = min(blk_start + r, valid_kv);

        for (uint tp = blk_start + simd_id; tp < blk_end; tp += simd_groups) {
            const ulong tok_idx = head_tok_base + (ulong)tp;
            const ulong kv_base = tok_idx * (ulong)p.head_dim;
            float partial = 0.0f;
            float v_val[8];

            if (KV_FMT == 0) {
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * k_f32[kv_base + d];
                        v_val[c] = v_f32[kv_base + d];
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            } else {
                const float ks = k_scales[tok_idx];
                const float vs = v_scales[tok_idx];
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * ((float)k_i8[kv_base + d] * ks);
                        v_val[c] = (float)v_i8[kv_base + d] * vs;
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            }
            const float score = simd_sum(partial);
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] = v_val[c];
                sg_active = true;
            } else if (score > sg_max) {
                const float factor = exp(sg_max - score);
                sg_sum = sg_sum * factor + 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] = acc[c] * factor + v_val[c];
                sg_max = score;
            } else {
                const float w = exp(score - sg_max);
                sg_sum += w;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] += w * v_val[c];
            }
        }
    }

    if (simd_lane == 0u) {
        sh.tg_max[simd_id] = sg_active ? sg_max : -FLT_MAX;
        sh.tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float global_max = -FLT_MAX;
    for (uint s = 0u; s < simd_groups; ++s) global_max = max(global_max, sh.tg_max[s]);

    if (simd_lane == 0u) {
        const float sm = sh.tg_max[simd_id];
        const float factor = (sh.tg_sum[simd_id] > 0.0f) ? exp(sm - global_max) : 0.0f;
        sh.tg_factor[simd_id] = factor;
        sh.tg_sum[simd_id] *= factor;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float total_sum = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) total_sum += sh.tg_sum[s];
        partial_ml[part_slot * 2ul + 0ul] = (total_sum > 0.0f) ? global_max : -FLT_MAX;
        partial_ml[part_slot * 2ul + 1ul] = total_sum;
    }

    for (uint c = 0u; c < num_chunks; ++c) {
        sh.tg_acc[simd_id][simd_lane] = acc[c] * sh.tg_factor[simd_id];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const uint d = c * 32u + simd_lane;
            if (d < p.head_dim) {
                float merged = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) merged += sh.tg_acc[s][simd_lane];
                partial_out[part_out_base + d] = merged;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_qsa_sdpa_splitk_f32(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* sel_blocks  [[buffer(3)]],
    device const uint* num_sel     [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    constant QsaSdpaParams& p      [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<0>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        sel_blocks, num_sel, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_splitk_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const float* k_scales   [[buffer(3)]],
    device const float* v_scales   [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<1>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        sel_blocks, num_sel, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_splitk_merge(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml  [[buffer(1)]],
    device float* out               [[buffer(2)]],
    constant QsaSdpaParams& p       [[buffer(3)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= p.n_heads || q_idx >= p.q_len) return;

    const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)head;
    const ulong ml_base = slot_idx * (ulong)p.num_splits;
    const ulong out_base = slot_idx * (ulong)p.head_dim;

    float gmax = -FLT_MAX;
    for (uint s = 0u; s < p.num_splits; ++s) {
        gmax = max(gmax, partial_ml[(ml_base + s) * 2ul + 0ul]);
    }
    float gsum = 0.0f;
    float scales[16];
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float sm = partial_ml[(ml_base + s) * 2ul + 0ul];
        const float sl = partial_ml[(ml_base + s) * 2ul + 1ul];
        const float sc = (sl > 0.0f) ? exp(sm - gmax) : 0.0f;
        scales[s] = sc;
        gsum += sl * sc;
    }
    const float inv_gsum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    for (uint d = simd_lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.num_splits; ++s) {
            if (scales[s] > 0.0f) {
                acc += partial_out[(ml_base + s) * (ulong)p.head_dim + (ulong)d] * scales[s];
            }
        }
        out[out_base + d] = acc * inv_gsum;
    }
}

// ============================================================================
// 7. MTP Combine Helper (`hyper[m, c, d] = fc_hid[m, c, d] + fc_emb[m, d]`)
// ============================================================================

kernel void qwen4_mtp_combine(
    device const float* fc_hid [[buffer(0)]], // [M * hc_count, D]
    device const float* fc_emb [[buffer(1)]], // [M, D]
    device float* hyper_out    [[buffer(2)]], // [M, hc_count, D]
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const float ev = fc_emb[(ulong)m * (ulong)p.d + (ulong)col];
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        const ulong idx = base + (ulong)c * (ulong)p.d + (ulong)col;
        hyper_out[idx] = fc_hid[idx] + ev;
    }
}
