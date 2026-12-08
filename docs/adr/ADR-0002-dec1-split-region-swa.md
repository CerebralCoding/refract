# ADR-0002: Config-Gated Split-Region Sliding-Window Attention in `dec[1]`

- **Status:** Accepted
- **Date:** 2026-12-08
- **Scope:** `PhotonConfig`, `RFRT` v2 binary schema, CPU Oracle (`forward`), CPU/Metal cached generation (`HierGen`, `HierGenMeta`, `RecGen`), Apple Silicon Metal inference & training/conversion (`metal4.0` & `metal4.1`).

---

## 1. Context and Motivation

Canonical PHOTON (`docs/PHOTON_SPEC.md`) runs the lowest token-level decoder `dec[1]` independently inside each chunk `k` of length `C_1`, conditioning solely on `R_1` coarse prefix vectors `U_k^{(1)}` and the `<= C_1 - 1` preceding tokens of the same chunk. While this gives exact `O(C_1)` per-chunk compute and zero persistent token KV memory, it creates a hard receptive-field cut at every chunk boundary: during fast distillation from a dense teacher (`SmolLM2-135M`, `32.66` PPL), `dec[1]` must re-encode fine-grained local lexical and syntactic state (the previous 1–128 tokens) purely through the `C_1`-compressed bottleneck, slowing convergence (`487.09` PPL at `12.24M` tokens for `L=2 unet`, `377.99` PPL for `L=1 15L/15L`).

Adding a **config-gated, bounded `O(1)` split-region sliding-window attention (SWA)** strictly inside `dec[1]` (`local_swa_window: u32 = 0`) preserves 100% canonical PHOTON when `local_swa_window == 0`, while allowing `W > 0` models to retain exact dense-teacher local token self-attention across chunk boundaries without reintroducing unbounded `O(T)` KV caches or breaking `RecGen` post-prefill encoder release.

---

## 2. Exact Mathematical Contract

Let `W = local_swa_window`.

- **Canonical Preservation (`W == 0`):** Every code path, tensor layout, RoPE position, attention mask, cache allocation, and RFRT v1/v2 checkpoint byte is 100% unchanged.
- **Split-Region SWA (`W > 0`, applies strictly to `dec[1]`, 0-based level index `0`):**
  All higher levels (`lvl >= 1`, i.e., `dec[2..L]`) and all encoders (`enc[1..L]`) remain unchanged canonical PHOTON.

### 2.1 Sequence Alignment & Zero Chunk-Boundary Blind Spots

Under Convention P (next-token prediction where `logits[p_target]` predicts token `t[p_target]` from `t[0..p_target-1]`):

1. **Position `0` (`logits[0]`):** Produced from the final prefix vector `U_0^{(1)}[R_1 - 1]` of chunk `0` (identical to canonical PHOTON; unsupervised in standard NLL).
2. **Every position `p_target in 1..T-1`:** Let input token index `p = p_target - 1` (`0 <= p <= T - 2`) and owning chunk index `k = floor(p / C_1)`:
   - **Ephemeral coarse prefix `U_k^{(1)}[0..R_1-1]`:**
     - Assigned monotonic global RoPE position **`pos_pref(k, r) = k * C_1 + r`** for `0 <= r < R_1`.
     - Self-attends strictly causally within the chunk's own prefix `0..r` (never attends to tokens, and is **never** written into the persistent token ring buffer).
   - **Token `t[p]` (`E_dec(t[p])`):**
     - Assigned monotonic global RoPE position **`pos_tok(p) = p + R_1`**.
     - Writes its `(K, V)` into the persistent `O(1)` token ring buffer at slot **`p mod (W + 1)`** (capacity `ring_cap = W + 1` slots).
     - Query `Q_tok[p]` attends causally over **two disjoint KV regions** concatenated into one softmax:
       1. **Region 1 (Ephemeral Coarse Prefix):** `U_k^{(1)}[0..R_1-1]` (`R_1` keys).
          Relative RoPE distance: `(p + R_1) - (k * C_1 + r) = R_1 + (p mod C_1) - r` — **identical** to canonical PHOTON's prefix-to-token distance!
       2. **Region 2 (Persistent Local Token Ring):** `t[q]` for all `q in [max(0, p - W), p]` inclusive (up to `W + 1` keys: up to `W` past tokens plus current token `p`).
          Relative RoPE distance: `(p + R_1) - (q + R_1) = p - q` — **identical** to dense `SmolLM2` self-attention!
     - The final `dec[1]` hidden state `h_tok[p]` projects through `lm_head` to produce **`logits[p + 1]`** (predicting `t[p + 1]`).

### 2.2 Causality & Receptive-Field Guarantees

- **Bit-for-bit Token Causality:**
  - `U_k^{(1)}` is computed strictly from chunks `< k`, i.e., tokens `0 .. k * C_1 - 1`, and `k * C_1 <= p < p + 1`.
  - Region 2 keys satisfy `q <= p < p + 1`.
  - Therefore perturbing any future token `t[p + 1]` causes exact `0.0` change on all outputs `0 .. p`.
- **Cross-Chunk Continuity & Bounded Window:**
  - For chunk boundary `p = k * C_1`, `t[k * C_1 - 1]` is in `[max(0, p - W), p]` for all `W >= 1`, so perturbing `t[k * C_1 - 1]` modifies `h_tok[k * C_1]` (and `logits[k * C_1]` directly via `t[k * C_1 - 1]`) even when `U_k^{(1)}` is held fixed.
  - Because `ring_cap = W + 1`, writing token `p` at slot `p mod (W + 1)` overwrites only token `p - W - 1`, preserving all `W` past tokens `p - W .. p - 1` intact. In a single `dec[1]` attention layer with fixed coarse prefix `U`, token `p - W - 1` has exact `0.0` influence on `h_tok[p]`.
  - Note: in an `N`-layer `dec[1]` stack, repeated local attention naturally composes a receptive field of up to `N * W` tokens across layers, while each layer's KV cache remains strictly `W + 1` slots.

---

## 3. Memory Formula & `RecGen` Residency

When `W > 0`, `dec[1]` allocates one additional fixed-size KV ring buffer `swa_kv` inside the core decode group (`core_decode_group`), with capacity `ring_cap = W + 1` slots per `dec[1]` layer:

```text
swa_kv_allocated_bytes = dec_layers[0] * 2 * (W + 1) * n_kv_heads[0] * head_dim[0] * sizeof(f32)
swa_kv_logical_bytes   = dec_layers[0] * 2 * min(tokens_ingested, W + 1) * n_kv_heads[0] * head_dim[0] * sizeof(f32)
```

For `SmolLM2-135M` (`n_kv_heads = 3`, `head_dim = 64`, `f32`) with `W = 128` (`ring_cap = 129`):
- Per `dec[1]` layer: `2 * 129 * 3 * 64 * 4 = 198,144 B` (`~193.5 KiB`).
- `L=2 unet` (`dec_layers[0] = 7`): `1,387,008 B` (`1.32 MiB` total, strictly `O(1)` regardless of generation length).
- `L=1 15L/15L` (`dec_layers[0] = 15`): `2,972,160 B` (`2.83 MiB` total, strictly `O(1)`).

Because `swa_kv` belongs purely to `dec[1]` (`core_decode_group`), `RecGen` dual post-prefill release (`lower_encoder_group` + optional `vision_tower_group`) remains **100% intact** with `0` lower-encoder dispatches during decode.

---

## 4. Cached Prefill & Decode Schedule

- **Prefill (`T_p == 0`):** Run `U_0^{(1)}[0..R_1-1]` into `dec_kv[0]` at RoPE `0..R_1-1`, set `swa_tokens_written = 0`, project `out(U_0^{(1)}[R_1 - 1])` -> `last_logits`.
- **Prefill (`T_p > 0`):**
  1. Run encoders and top-down `dec[L..2]` across all prompt chunks covering `N_pref = ceil(T_p / C_1)` level-1 chunks, leaving `dec_kv[1..L-1]` positioned on the active open chunk.
  2. Run `dec[1]` layer-by-layer over all `N_pref` prefixes (`U_0..U_{N_pref-1}`) and all `T_p` prompt tokens `t[0..T_p-1]` using linear temporary token KV buffers (preventing multi-token ring overwrite hazards when `T_p > W + 1`), then copy the tail `[max(0, T_p - (W + 1)), T_p)` into `swa_kv[layer, p mod (W + 1)]`.
  3. Project `out(t[T_p - 1])` -> `last_logits` (predicting `t[T_p]`) and store `active_token_rec`.
  4. If `T_p mod C_1 != 0`, persist `U_{N_pref-1}`'s K/V into `dec_kv[0]`. If `T_p mod C_1 == 0`, compute `U_{q_1}` from `active_rec_state[0]` and load it into `dec_kv[0]` at RoPE `q_1 * C_1 + 0..R_1-1` **without** modifying `swa_kv`, `active_token_rec`, or `last_logits`.
- **Single-Token Decode (`p = tokens_ingested` before increment):**
  - Always step `dec[1]` with 1 token `E_dec(tok)` at RoPE `p + R_1` using the active `dec_kv[0]` (`U_k`), writing `(K, V)` to `swa_kv[p mod (W + 1)]`, attending over `dec_kv[0][0..R_1-1]` + `swa_kv[max(0, p - W)..p]`, and updating `active_token_rec` and `last_logits`.
  - If the token completes chunk `k` (`open_tokens_len == C_1`), subsequently run the `HierGen`/`HierGenMeta`/`RecGen` chunk-boundary cascade, which refreshes `dec_kv[0]` with `U_{k+1}` at RoPE `(k + 1) * C_1 + r` **without** touching `swa_kv`, `active_token_rec`, or `last_logits`.

---

## 5. RFRT v2 Binary Schema Extension

Backward compatibility with all existing RFRT v1 and v2 checkpoints is preserved with zero metadata size change:

- **Section A (Fixed 128-byte Header, `flags` at offset `8`):**
  - Add `FLAG_HAS_SWA_WINDOW: u32 = 1 << 2` (`0x0000_0004`), allowed only in `FORMAT_VERSION_V2` (`KNOWN_FLAGS_MASK_V2 = FLAG_IS_SYNTHETIC_FIXTURE | FLAG_HAS_VISION_TOWER | FLAG_HAS_SWA_WINDOW`).
  - `FORMAT_VERSION_V1` retains `KNOWN_FLAGS_MASK_V1 = FLAG_IS_SYNTHETIC_FIXTURE`.
- **Section B (Base Metadata Block, 40 bytes at offset `128`):**
  - Repurpose 4 naturally aligned bytes `meta_bytes[32..36]` (file offset `160..164`) from the previously reserved `meta_bytes[30..40]` tail as `local_swa_window: u32` (little-endian).
  - Remaining reserved bytes `meta_bytes[30..32]` and `meta_bytes[36..40]` MUST be `0x00`.
- **Strict Anti-Spoofing Coupling:**
  - `FLAG_HAS_SWA_WINDOW` set (`1`) **iff** `local_swa_window > 0`.
  - `FLAG_HAS_SWA_WINDOW` set with `local_swa_window == 0` -> rejected with `error.UnsupportedFlags`.
  - `FLAG_HAS_SWA_WINDOW` clear with `local_swa_window > 0` -> rejected with `error.InvalidMetadata`.
  - `FORMAT_VERSION_V1` with `FLAG_HAS_SWA_WINDOW` -> rejected with `error.UnsupportedFlags`.
  - When `local_swa_window == 0` and no vision tower is attached, writers continue emitting `FORMAT_VERSION_V1` identically.

---

## 6. Verification & Parity Requirements

1. **Causality:** Perturbing `t[p + 1]` produces exact `0.0` diff on `logits[0..p]` and `h_tok[0..p-1]`.
2. **Cross-Chunk Continuity & Window Bound:** Perturbing `t[k * C_1 - 1]` changes `dec[1]` output at `k * C_1` when `W > 0` (unlike `W == 0`), while perturbing `t[p - W - 1]` with fixed `U` yields exact `0.0` diff on single-layer `dec[1]` SWA attention.
3. **Cached vs Uncached CPU Parity:** `forward` vs CPU `HierGen`/`HierGenMeta`/`RecGen` max abs diff `<= 1e-5` across arbitrary prompt lengths and rollouts exceeding `W`.
4. **CPU vs Metal Parity:** `HierGen` & `RecGen` (`.f32`, `.i8_row`, `.i8_row_f16`), long `> W` rollouts wrapping the ring buffer multiple times, max abs diff `<= 1e-4`, `0` lower-encoder dispatches after release, bounded `O(1)` ring memory, `live_buffer_count == 0`.
5. **Training Forward & Backward Parity:** CPU-vs-Metal gradient parity `<= 1e-4` and finite-difference gradient check `<= 1e-3`.
6. **RFRT v2 Round-Trip & Anti-Spoofing:** v1/v2 compatibility, flag/window mismatch rejection, non-zero reserved byte rejection, `refract inspect` reporting.
