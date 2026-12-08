#include <metal_stdlib>
using namespace metal;

struct ProbeVecParams {
    uint count;
};

// Elementwise FP32 vector addition: out[i] = a[i] + b[i]
kernel void probe_vec_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ProbeVecParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        out[gid] = a[gid] + b[gid];
    }
}

// Stage-1 FP32 dot-product reduction using SIMD-group and threadgroup reductions.
// Writes one partial sum per threadgroup into `partials[tg_id]`.
kernel void probe_dot_partial_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant ProbeVecParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup float simd_totals[32];

    float val = (gid < params.count) ? (a[gid] * b[gid]) : 0.0f;
    float sg_sum = simd_sum(val);

    if (simd_lane == 0) {
        simd_totals[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float lane_val = (simd_lane < simd_groups) ? simd_totals[simd_lane] : 0.0f;
        float tg_sum = simd_sum(lane_val);
        if (simd_lane == 0) {
            partials[tg_id] = tg_sum;
        }
    }
    (void)tid;
    (void)tg_size;
}

// Stage-2 FP32 sum reduction over a contiguous array into `out[0]` (single threadgroup).
kernel void probe_reduce_sum_f32(
    device const float* input [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant ProbeVecParams& params [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup float simd_totals[32];

    float acc = 0.0f;
    for (uint i = tid; i < params.count; i += tg_size) {
        acc += input[i];
    }

    float sg_sum = simd_sum(acc);
    if (simd_lane == 0) {
        simd_totals[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float lane_val = (simd_lane < simd_groups) ? simd_totals[simd_lane] : 0.0f;
        float total = simd_sum(lane_val);
        if (simd_lane == 0) {
            out[0] = total;
        }
    }
}
