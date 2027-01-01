// SPDX-License-Identifier: Apache-2.0
// Composable Refract Zero-Copy GPU PLE N-Gram Gather Core (`RefractPleEngramGatherCore`).
//
// Genuine `quickgroup_fusion` KGDAG kernel group for NGRAM-HINT4 (`L4G16M8-B128F-V2`, 76 B/row)
// zero-copy UMA gather:
//   - ONE shared `RefractPleEngramGatherCore` (4 simdgroups/TG = 128 threads; 1 simdgroup = 32 lanes
//     per `(seq, head)` row; 0 B SMEM; 0 barriers; zero LUT memory):
//       1. Lane 0 resolves `row_off = w_off[h] + row_id * row_bytes` via `Binding::in_t` and
//          broadcasts across 32 lanes.
//       2. All 32 lanes decode 4 nibbles/lane via the exact zero-LUT formula
//          (`halfbits-s384-o192-ns16-nd16-b13-d18-abs`, matching `PleDecodeHint4v2S16D16Store`
//          to 0 ULP) and store via `Binding::store_t`.
//   - Swappable `Binding::in_t` row-offset loader:
//       * `PlePreHashedRowIdsLoader`: reads Refract's pre-hashed `[seq_len, n_heads]` u32 `row_ids`
//         and per-head byte offsets `w_off[0..16)` from `params_u64`.
//   - Swappable `Binding::store_t` row decoders:
//       * `PleDecodeNgramHint4F32Store`: writes vectorized `float4` `[seq_len, n_heads, 128]` FP32.
//       * `PleDecodeNgramHint4Bf16Store`: writes vectorized `vec<bfloat, 4>` `[seq_len, n_heads, 128]` BF16.
//
// Grid: `(ceilDiv(seq_len * n_heads, 4), 1, 1)`, TG: `(128, 1, 1)`.

#ifndef QS_REFRACT_PLE_ENGRAM_GATHER_QKH_HPP
#define QS_REFRACT_PLE_ENGRAM_GATHER_QKH_HPP

namespace qs_hooks {

/// `Binding::in_t` loader reading pre-hashed `[seq_len, n_heads]` u32 `row_ids` and per-head
/// table byte offsets `params_u64[4 + h]`.
///
/// `params_u64` layout (20 x uint64 = 160 B):
///   [0]      = seq_len
///   [1]      = n_heads (1..16)
///   [2]      = head_dim (<= 128)
///   [3]      = row_bytes (76 for NGRAM-HINT4)
///   [4..20)  = per-head byte offset `w_off[h]` inside `table`
struct PlePreHashedRowIdsLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_row_ids[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ulong resolve_row_off(
        QS_CONST_REF(Bindings) b,
        uint sg_global,
        uint h,
        ulong row_bytes
    ) {
        const device ulong* params = reinterpret_cast<const device ulong*>(b.qs__op_params_u64);
        const device uint* row_ids = reinterpret_cast<const device uint*>(b.qs__op_row_ids);
        const ulong row_id = ulong(row_ids[sg_global]);
        return params[4u + h] + row_id * row_bytes;
    }
#endif
};

#if defined(__METAL_VERSION__)
static QS_DEVICE QS_FORCEINLINE uint refract_ple_load_u32_unaligned(const device uchar* b, ulong o) {
    return uint(b[o]) | (uint(b[o + 1ul]) << 8) | (uint(b[o + 2ul]) << 16) | (uint(b[o + 3ul]) << 24);
}

static QS_DEVICE QS_FORCEINLINE void refract_ple_decode_sd(uint sel, thread float& s, thread float& d) {
    constexpr float kScale = 0x1.0f06b0p+14f;
    constexpr float kShift = 0x1.4a1c1ep+0f;
    s = float((sel & 0xFu) + 13u) * kScale;
    d = metal::fma(float(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
}
#endif

/// `Binding::store_t` NGRAM-HINT4 (`L4G16M8-B128F-V2`, 76 B/row) -> FP32 decoder (0 ULP).
struct PleDecodeNgramHint4F32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        float out = (float)v;
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void decode_and_store(
        QS_CONST_REF(Bindings) b,
        ulong row_off,
        ulong out_base,
        uint dim,
        uint lane
    ) {
        const device uchar* tb = reinterpret_cast<const device uchar*>(b.qs__op_table);
        device float* out = reinterpret_cast<device float*>(b.qs__op_out);
        uint sel_lo = 0u;
        uint sel_hi = 0u;
        uint sc_bits = 0u;
        if (lane == 0u) {
            if ((row_off & 3ul) == 0ul) {
                const device uint* meta = reinterpret_cast<const device uint*>(tb + row_off + 64ul);
                sel_lo = meta[0];
                sel_hi = meta[1];
                sc_bits = meta[2];
            } else {
                sel_lo = refract_ple_load_u32_unaligned(tb, row_off + 64ul);
                sel_hi = refract_ple_load_u32_unaligned(tb, row_off + 68ul);
                sc_bits = refract_ple_load_u32_unaligned(tb, row_off + 72ul);
            }
        }
        sel_lo = simd_broadcast(sel_lo, ushort(0));
        sel_hi = simd_broadcast(sel_hi, ushort(0));
        sc_bits = simd_broadcast(sc_bits, ushort(0));
        const float sc = as_type<float>(sc_bits);

        if (dim == 128u && (row_off & 1ul) == 0ul) {
            const uint g = lane >> 2u;
            const uint sel = (((g < 4u) ? sel_lo : sel_hi) >> ((g & 3u) * 8u)) & 0xFFu;
            float s, d;
            refract_ple_decode_sd(sel, s, d);

            const ushort packed = *reinterpret_cast<const device ushort*>(tb + row_off + ulong(lane * 2u));
            const uint4 codes(
                uint(packed & 0xFu),
                uint((packed >> 4u) & 0xFu),
                uint((packed >> 8u) & 0xFu),
                uint(packed >> 12u)
            );
            const ushort4 h_bits = ushort4(((codes & 7u) * 384u + 192u) | ((codes & 8u) << 12u));
            const float4 lv = float4(int4(metal::rint(metal::fma(float4(as_type<half4>(h_bits)), s, d))));
            *reinterpret_cast<device float4*>(out + out_base + ulong(lane * 4u)) = sc * lv;
            return;
        }

        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 4u;
            const uint cb = uint(tb[row_off + ulong(i >> 1u)]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4u);
            const uint sel = (((g < 4u) ? sel_lo : sel_hi) >> ((g & 3u) * 8u)) & 0xFFu;
            float s, d;
            refract_ple_decode_sd(sel, s, d);
            const ushort h_bits = ushort(((code & 7u) * 384u + 192u) | ((code & 8u) << 12u));
            const float lv = float(int(metal::rint(metal::fma(float(as_type<half>(h_bits)), s, d))));
            out[out_base + ulong(i)] = sc * lv;
        }
    }
#endif
};

/// `Binding::store_t` NGRAM-HINT4 (`L4G16M8-B128F-V2`, 76 B/row) -> BF16 decoder (0 ULP).
struct PleDecodeNgramHint4Bf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        qs_bf16 out;
        out.bits = (qs_u16)v;
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void decode_and_store(
        QS_CONST_REF(Bindings) b,
        ulong row_off,
        ulong out_base,
        uint dim,
        uint lane
    ) {
        const device uchar* tb = reinterpret_cast<const device uchar*>(b.qs__op_table);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        uint sel_lo = 0u;
        uint sel_hi = 0u;
        uint sc_bits = 0u;
        if (lane == 0u) {
            if ((row_off & 3ul) == 0ul) {
                const device uint* meta = reinterpret_cast<const device uint*>(tb + row_off + 64ul);
                sel_lo = meta[0];
                sel_hi = meta[1];
                sc_bits = meta[2];
            } else {
                sel_lo = refract_ple_load_u32_unaligned(tb, row_off + 64ul);
                sel_hi = refract_ple_load_u32_unaligned(tb, row_off + 68ul);
                sc_bits = refract_ple_load_u32_unaligned(tb, row_off + 72ul);
            }
        }
        sel_lo = simd_broadcast(sel_lo, ushort(0));
        sel_hi = simd_broadcast(sel_hi, ushort(0));
        sc_bits = simd_broadcast(sc_bits, ushort(0));
        const float sc = as_type<float>(sc_bits);

        if (dim == 128u && (row_off & 1ul) == 0ul) {
            const uint g = lane >> 2u;
            const uint sel = (((g < 4u) ? sel_lo : sel_hi) >> ((g & 3u) * 8u)) & 0xFFu;
            float s, d;
            refract_ple_decode_sd(sel, s, d);

            const ushort packed = *reinterpret_cast<const device ushort*>(tb + row_off + ulong(lane * 2u));
            const uint4 codes(
                uint(packed & 0xFu),
                uint((packed >> 4u) & 0xFu),
                uint((packed >> 8u) & 0xFu),
                uint(packed >> 12u)
            );
            const ushort4 h_bits = ushort4(((codes & 7u) * 384u + 192u) | ((codes & 8u) << 12u));
            const float4 lv = float4(int4(metal::rint(metal::fma(float4(as_type<half4>(h_bits)), s, d))));
            const vec<bfloat, 4> out4(
                bfloat(sc * lv.x),
                bfloat(sc * lv.y),
                bfloat(sc * lv.z),
                bfloat(sc * lv.w)
            );
            *reinterpret_cast<device vec<bfloat, 4>*>(out + out_base + ulong(lane * 4u)) = out4;
            return;
        }

        for (uint i = lane; i < dim; i += 32u) {
            const uint g = i >> 4u;
            const uint cb = uint(tb[row_off + ulong(i >> 1u)]);
            const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4u);
            const uint sel = (((g < 4u) ? sel_lo : sel_hi) >> ((g & 3u) * 8u)) & 0xFFu;
            float s, d;
            refract_ple_decode_sd(sel, s, d);
            const ushort h_bits = ushort(((code & 7u) * 384u + 192u) | ((code & 8u) << 12u));
            const float lv = float(int(metal::rint(metal::fma(float(as_type<half>(h_bits)), s, d))));
            out[out_base + ulong(i)] = bfloat(sc * lv);
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable zero-copy GPU PLE n-gram gather core.
/// Grid: `(ceilDiv(seq_len * n_heads, 4), 1, 1)`, TG: `(128, 1, 1)` (4 simdgroups/TG).
struct RefractPleEngramGatherCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t RowOffsetLoader;
        typedef typename Binding::store_t RowDecoder;

        const uint sg_local = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint sg_global = qs_tgid3.x * 4u + sg_local;

        const device ulong* params = reinterpret_cast<const device ulong*>(b.qs__op_params_u64);
        const uint seq_len = uint(params[0]);
        const uint n_heads = uint(params[1]);
        if (sg_global >= seq_len * n_heads) return;

        uint h;
        if ((n_heads & (n_heads - 1u)) == 0u) {
            h = sg_global & (n_heads - 1u);
        } else {
            h = sg_global % n_heads;
        }
        const uint dim = uint(params[2]);
        const ulong row_bytes = params[3];

        uint off_lo = 0u;
        uint off_hi = 0u;
        if (lane == 0u) {
            const ulong row_off = RowOffsetLoader::resolve_row_off(b, sg_global, h, row_bytes);
            off_lo = uint(row_off);
            off_hi = uint(row_off >> 32);
        }
        off_lo = simd_broadcast(off_lo, ushort(0));
        off_hi = simd_broadcast(off_hi, ushort(0));
        const ulong row_off = (ulong(off_hi) << 32) | ulong(off_lo);

        const ulong out_base = ulong(sg_global) * ulong(dim);
        RowDecoder::decode_and_store(b, row_off, out_base, dim, lane);
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_REFRACT_PLE_ENGRAM_GATHER_QKH_HPP
