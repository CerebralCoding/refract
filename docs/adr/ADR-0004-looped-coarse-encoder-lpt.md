# ADR-0004: Looped Top Coarse Encoder (`enc[L]`) with LPT Recursion-1 Shared KV

- **Status:** Superseded / Pruned from runtime (see git history & `research/HILLCLIMB.md`; flag bit `1 << 3` retired as `FLAG_RETIRED_LOOPED_TOP_ENCODER`)
- **Date:** 2026-12-08
- **Supersedes / Extends:** [ADR-0002](ADR-0002-dec1-split-region-swa.md), [ADR-0003](ADR-0003-jepa-lrec-and-int8-kv.md), [CHECKPOINT_SCHEMA.md](../CHECKPOINT_SCHEMA.md)
- **References:**
  - *Latent-KV / Looped Pre-trained Transformers (LPT) Recursion-1 Shared KV* (`arXiv:2610.02383`)
  - *Closing the Loop: Residual Input Mixing for Looped Transformers* (`arXiv:2610.00673`)

## Context

In Refract-v2's `L = 2` hierarchical U-Net (`SmolPHOTON-135M`, `C1 = 4, C2 = 4`, total `16×` compression), the top coarse encoder `enc[L]` operates on only `T / 16` coarse steps (`32` steps at `T = 512`, `131` steps at `T = 2,101`).
Because `enc[L]` runs once per `16` output tokens and is already permanently resident in `core_decode_group`, repeating `enc[L]` for `R > 1` recurrent passes increases effective coarse reasoning depth at tiny amortized FLOP cost (`O(R * (T / 16))`) and **zero** extra transformer weight parameters.

Naively looping a causal transformer multiplies its KV cache by `R` and causes an immediate distribution shift when retrofitting an `R = 1` checkpoint.
Rung 3 resolves both issues via **LPT Recursion-1 Shared KV** (`1×` KV cache invariant with `R`) and **zero-shock gated residual updates** (`tanh(0) = 0`).

## Decision

### 1. Config Gate & Parameters

Add `top_encoder_loops: u32 = 1` (`>= 1`) to `PhotonConfig` and `HierarchyMeta`:

- **`top_encoder_loops == 1` (default):** Exact existing PHOTON / Rung 1 / Rung 2 behavior. Zero extra parameters, zero extra tensors, zero header flags, byte-for-byte identical `RFRT` files.
- **`top_encoder_loops > 1` (`R >= 2`):** Adds exactly **2 learned FP32 scalar tensors** in `WeightGroup.top_encoder` (`core_decode_group`):
  - `top_enc_loop.in_alpha` (shape `[1]`, init `0.0` → `g_in = sigmoid(0) = 0.5`)
  - `top_enc_loop.out_alpha` (shape `[1]`, init `0.0` → `g_out = tanh(0) = 0.0`)

### 2. Exact Forward Mathematical Contract

Let `h_0 = A^{(L)} ∈ R^{M × D}` be the input sequence to the top coarse encoder `enc[L]` (`lvl = L - 1`), and define:

```text
g_in  = sigmoid(in_alpha) = 1 / (1 + exp(-in_alpha))
g_out = tanh(out_alpha)
```

- **Loop `r = 0` (Writes `KV^(L)`):**
  Run all `N` layers of `enc[L]` plus `enc[L].final_norm` on `h_0`, projecting `Q_0, K_0, V_0`, applying RoPE to `Q_0, K_0`, and writing `(K_{0, l}, V_{0, l})` into `KV^(L)` (FP32 or INT8 in Metal inference):
  ```text
  h_1 = enc_full(h_0; write KV^(L))   // includes enc[L].final_norm
  ```
- **Loops `r = 1 .. R - 1` (LPT Recursion-1 Shared KV — Read-Only on `KV^(L)`):**
  1. Residual input mixing (*Closing the Loop*):
     ```text
     x_in^{(r)} = (1 - g_in) * h_0 + g_in * h_r
     ```
  2. Query-only shared-KV encoder stack:
     Run layers `l = 0 .. N - 1` of `enc[L]` starting from `x_in^{(r)}`. At each layer `l`:
     - `normed = RMSNorm(h, attn_norm_l)`
     - Compute **only** `Q_r = RoPE(normed @ W_{q, l}^T)` (skip `W_k`, `W_v`, `RoPE(K)`, and KV cache append).
     - Attend strictly causally (`0 .. pos`) against loop-0's already-written `KV^(L)_l` (`kv_len = old_len + M`, **never** advancing `kv_cache.len`).
     - Complete `W_o`, residual add, FFN RMSNorm, SwiGLU FFN, and residual add.
  3. Apply `enc[L].final_norm` to produce `enc_out_r = final_norm(stack_out_r)`.
  4. Residual gated update:
     ```text
     h_{r+1} = h_r + g_out * (enc_out_r - h_r)
     ```
- **Output:** `X^{(L)} = h_R`.

Applying `final_norm` at the end of every loop keeps `h_r` and `enc_out_r` in the same normalized manifold and guarantees **exact zero-shock identity** when `out_alpha = 0`: `g_out = tanh(0) = 0 ⇒ h_R == h_1` bit-for-bit, with identical `KV^(L)` and zero loss shock when resuming an `R = 1` checkpoint into `R > 1`.

### 3. Causality, KV Memory Invariance & RecGen Compatibility

- **Strict Causality:** At coarse step `m`, loop `0` writes `KV^(L)[m]` depending only on `0..m`, and loops `1..R-1` attend only to `KV^(L)[0..m]`. Perturbing any future coarse step `> m` produces exact `0.0` change at `<= m`.
- **`1×` KV Memory Invariance:** Only loop `0` appends to `enc_kv[L-1]`. Loops `1..R-1` read `enc_kv[L-1]` read-only, so `KV^(L)` allocation is strictly invariant with `R` (`enc_kv_alloc(R) == enc_kv_alloc(1)`), under both `--kv-quant f32` and `--kv-quant i8`.
- **RecGen & Lower-Encoder Release:** `enc[L]` and `top_enc_loop.{in,out}_alpha` live in `core_decode_group`, remaining 100% compatible with `W = 128` SWA, `INT8 KV^(2)`, `INT8 NAX`, and `--release-lower-encoders`.

### 4. `RFRT` v2 Binary Header Extension

- Add `FLAG_HAS_LOOPED_TOP_ENCODER: u32 = 1 << 3` to `KNOWN_FLAGS_MASK_V2` (`FORMAT_VERSION_V2` only; `FORMAT_VERSION_V1` continues to allow only `FLAG_IS_SYNTHETIC_FIXTURE`).
- Repurpose Section B Base Metadata Block bytes `36..40` (previously `reserved_hi` zero bytes) as `top_encoder_loops: u32` (little-endian):
  - When `FLAG_HAS_LOOPED_TOP_ENCODER == 0`: bytes `36..40` MUST be `0`, decoded as `top_encoder_loops = 1`. Any non-zero bytes without the flag fail validation (`error.InvalidMetadata`).
  - When `FLAG_HAS_LOOPED_TOP_ENCODER != 0`: format version MUST be `>= 2` and stored `top_encoder_loops` MUST be `>= 2` (values `0` or `1` fail validation with `error.UnsupportedFlags`).
  - Writers emit `FLAG_HAS_LOOPED_TOP_ENCODER` and `top_encoder_loops` iff `top_encoder_loops > 1`, auto-selecting `FORMAT_VERSION_V2`.

### 5. Exact BPTT Gradient Flow

During training with `R > 1`, loop `0` caches its full per-layer activations (`k_rot`, `v_buf`, etc.) and loops `r = 1 .. R - 1` cache their own query/FFN activations while sharing loop `0`'s `k_rot` and `v_buf`.
In the backward pass:

1. Initialize `d_h = dX^{(L)}`, `d_h_0_accum = 0`, `d_g_in = 0`, `d_g_out = 0`, and per-layer shared KV gradient accumulators `dK_0_accum[l] = 0`, `dV_0_accum[l] = 0`.
2. For `r = R - 1` down to `1`:
   - `d_g_out += <enc_out_r - h_r, d_h>`
   - `d_enc_out_r = g_out * d_h`
   - `d_h_prev = (1 - g_out) * d_h`
   - Backprop `d_enc_out_r` through `enc[L]` using loop `r`'s cache and loop `0`'s `k_rot, v_buf`:
     - Accumulate `final_norm`, FFN, `W_o`, `W_q`, and `attn_norm` gradients into `enc[L]` gradients.
     - Accumulate attention `dK_r, dV_r` into `dK_0_accum[l], dV_0_accum[l]` (never into loop `r`'s `W_k`, `W_v`, or `d_x_in_r`).
     - Backprop `dQ_r` through RoPE and `W_q` into `d_x_in_r`.
   - `d_g_in += <h_r - h_0, d_x_in_r>`
   - `d_h_0_accum += (1 - g_in) * d_x_in_r`
   - `d_h = d_h_prev + g_in * d_x_in_r`
3. For loop `r = 0`:
   - Backprop `d_h` through loop `0`'s cache, adding `dK_0_accum[l]` to `dK_0` and `dV_0_accum[l]` to `dV_0` **before** RoPE-K backward and `W_k`/`W_v` backward.
   - Add `d_h_0_accum` to `d_agg` (`dA^{(L)}`).
4. Scalar gate gradients:
   - `d_in_alpha += d_g_in * g_in * (1 - g_in)`
   - `d_out_alpha += d_g_out * (1 - g_out * g_out)`

At Step 0 (`out_alpha = 0`), `1 - g_out^2 = 1` and `d_g_out = <enc_out_{R-1} - h_1, dX^{(L)}> ≠ 0`, so `out_alpha` immediately receives an informative gradient on Step 1 without any step-0 loss shock.

## Consequences

- **Frozen Baselines Preserved:** All `R = 1` models (`W = 0` canonical PHOTON and `W = 128` Rung 1/2) are unaffected in parameters, memory, math, and checkpoint format.
- **Controlled Empirical Gate:** Adoption as default in Rung 4+ is strictly gated on a matched-token A/B (`R = 1` vs `R = 3`, identical `+6.13M` tokens from `smolphoton-135m-rung2.rfrt`) recorded in `research/HILLCLIMB.md`.
