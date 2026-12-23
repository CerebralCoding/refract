#include <metal_stdlib>
using namespace metal;

struct PoolParams { uint width, c, mode; float eps; };
struct PoolStats { float ratio, gain; uint zero, clipped; };

kernel void phase8_pool(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    device PoolStats *stats [[buffer(2)]],
    constant PoolParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[9][4];
    threadgroup float gain;
    threadgroup bool take_last;
    float norm[9] = {};
    src += ulong(group) * p.c * p.width;
    dst += ulong(group) * p.width;
    for (uint j = tid; j < p.width; j += 128) {
        float mu = 0;
        for (uint r = 0; r < p.c; ++r) {
            const float x = src[r*p.width + j];
            norm[r] += x*x;
            mu += x;
        }
        mu /= float(p.c);
        norm[p.c] += mu*mu;
        dst[j] = mu;
    }
    for (uint r = 0; r <= p.c; ++r) {
        const float sq = simd_sum(norm[r]);
        if (lane == 0) partial[r][sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float rms = 0, energy = 0;
        for (uint r = 0; r <= p.c; ++r) {
            norm[r] = partial[r][0] + partial[r][1] + partial[r][2] + partial[r][3];
            if (r < p.c) {
                rms += sqrt(norm[r] / float(p.width) + p.eps);
                energy += norm[r];
            }
        }
        rms /= float(p.c);
        energy /= float(p.c);
        const float sq = norm[p.c];
        const float mu_rms = sqrt(sq / float(p.width) + p.eps);
        const float ratio = rms > 0 ? mu_rms / rms : 0;
        take_last = p.mode == 2 || (p.mode == 4 && (sq == 0 || ratio < 1e-3f));
        gain = 1;
        bool clipped = false;
        if (!take_last && p.c > 1) {
            if (p.mode == 0 || p.mode == 4) {
                gain = rms / max(mu_rms, 1e-6f);
                clipped = mu_rms < 1e-6f;
            } else if (p.mode == 3) {
                gain = sqrt(max(energy, 1e-12f) / max(sq, 1e-12f));
                clipped = sq < 1e-12f;
            }
        }
        stats[group] = PoolStats{ratio, gain, uint(sq == 0), uint(clipped)};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < p.width; j += 128) {
        dst[j] = take_last ? src[(p.c-1)*p.width + j] : dst[j] * gain;
    }
}

struct GateParams { uint heads, count; float decay, writes; };

// softplus^-1(factor * softplus(x)); cap -log(1-beta) on the write path.
static inline float phase8_gate(float x, float factor, bool write) {
    if (x < -16.0f) return x + log(factor);
    const float t = exp(-abs(x));
    const float z = 1.0f + t;
    const float sp = max(0.0f, x) + (z == 1.0f ? t : t * log(z) / (z - 1.0f));
    const float y = factor * (write ? min(sp, 13.81551056f) : sp);
    if (y > 16.0f) return y;
    if (y < 0.125f) return log(y) + 0.5f*y + y*y*(1.0f/24.0f - y*y/2880.0f);
    return log(exp(y)-1.0f);
}

kernel void phase8_gates(
    device float *a [[buffer(0)]],
    device float *b [[buffer(1)]],
    device const float *dt [[buffer(2)]],
    constant GateParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    const float bias = dt[i % p.heads];
    if (p.decay != 1.0f) a[i] = phase8_gate(a[i] + bias, p.decay, false) - bias;
    if (p.writes != 1.0f) b[i] = phase8_gate(b[i], p.writes, true);
}
