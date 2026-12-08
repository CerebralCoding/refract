# ADR-0003: Norm-Aware JEPA/EMA `L_rec`, 1-Step `RecGen` Scheduled Rollout, and Symmetric INT8 Global `KV` Quantization

- **Status:** Accepted
- **Date:** 2026-12-08
- **Scope:** Apple Silicon Metal inference (`MetalKvCache`, `MetalSession`, `PhotonKernelLib`, `refract generate`), conversion/distillation training (`LossConfig`, `MetalDistillEngine`, `refract-convert`), MSL 4.0 & MSL 4.1 (`macOS 26.0+`).
- **Frozen Baseline Guarantee:** Canonical ACL 2026 PHOTON (`local_swa_window = 0`, `kv_precision = .f32`, `rec_loss_mode = .cosine`, `rec_scheduled_p = 0.0`) remains 100% untouched.

---

## 1. Context and Motivation

Rung 1 (`ADR-0002`, `research/SWA_EXPERIMENT.md`) demonstrated that bounded split-region Sliding-Window Attention (`W = 128`) in `dec[1]` lowers `SmolPHOTON-135M` (`L=2 unet`) held-out WikiText-2 `val_ppl_64` from `487.09` to `103.24` (`12.24M` tokens) and `81.06` (`22.44M` tokens), while collapsing `64`-token `HierGen`-vs-`RecGen` drift (`KL: 9.9692 -> 0.0001`). However, three architectural and systems questions remain open for Refract-v2:

1. **Cosine-Only `L_rec` Norm Blindness:** Pure cosine distance $1 - \cos(\hat{X}^{(l-1)}, X^{(l-1)})$ is strictly scale-invariant; $\hat{X}^{(l-1)}$ can drift arbitrarily in $\ell_2$ norm relative to $X^{(l-1)}$ while appearing low-loss, destabilizing `chunker[L]` (`rmsnorm_linear` / `linear`) during long `RecGen` rollouts past $W$.
2. **`RecGen` Exposure Bias & `> W` Coarse-Prefix Utilization:** During teacher-forced training at `T = 256`, `chunker[L]` only sees clean encoder states $X^{(L-1)}$ and `dec[1]` SWA spans half the window ($W = 128$). Training at `T = 512` ($> 4 \times W$) with 1-step scheduled latent rollout forces `enc[2] -> dec[2] -> conv[1]` to carry genuine long-range $> W$ context and trains `chunker[L]`/`enc[L]` for invariance to recursive reconstruction noise at zero inference cost.
3. **Coarse Global `KV` Footprint at Long Contexts:** Even with `RecGen` lower-encoder release (`O(T / B)` top-level `KV^(L)`), storing `enc_kv` in FP32 uses `4×` more unified memory than necessary. Quantizing persistent coarse encoder KV caches to symmetric per-token-per-head INT8 on GPU shrinks global KV allocation by `~3.8×` vs FP32 (`~1.9×` vs FP16) with zero retraining and 100% compatibility with dual post-prefill release (`vision_tower_group` + `lower_encoder_group`).

---

## 2. Norm-Aware JEPA/EMA `L_rec` (`--rec-loss-mode jepa-smooth-l1`)

Let `pred` = $\hat{X}_k^{(l-1)} \in \mathbb{R}^D$ and `target` = $X_{\text{ema},k}^{(l-1)} \in \mathbb{R}^D$ (stop-gradient EMA target encoder output during training, or stop-gradient live encoder state $X_k^{(l-1)}$ when EMA is inactive or during stateless evaluation).

- **Canonical Mode (`rec_loss_mode = .cosine`, default):**
  $$L_{\text{rec}}^{\text{cos}}(\hat{x}, y) = 1 - \frac{\langle \hat{x}, y \rangle}{\max(\|\hat{x}\|_2 \|y\|_2, \varepsilon)}$$
- **JEPA Norm-Aware Mode (`rec_loss_mode = .jepa_smooth_l1`):**
  $$L_{\text{rec}}^{\text{jepa}}(\hat{x}, y) = w_{\cos} \left(1 - \frac{\langle \hat{x}, y \rangle}{\max(\|\hat{x}\|_2 \|y\|_2, \varepsilon)}\right) + w_{\ell_1} \cdot \frac{1}{D}\sum_{d=0}^{D-1} \operatorname{SmoothL1}_\beta(\hat{x}_d - y_d)$$
  where $\operatorname{SmoothL1}_\beta(e) = \frac{e^2}{2\beta}$ for $|e| < \beta$ and $|e| - \frac{\beta}{2}$ otherwise (default $w_{\cos} = 1.0$, $w_{\ell_1} = 1.0$, $\beta = 1.0$, $\tau_{\text{ema}} = 0.996$).
- **EMA Target Encoder Update:** For lower encoder parameters $\theta_{\text{lower}}$ (`enc_embed`, `chunker[0..L-2]`, `encoder[0..L-2]`), after each optimizer step:
  $$\theta_{\text{ema}} \leftarrow \tau_{\text{ema}} \theta_{\text{ema}} + (1 - \tau_{\text{ema}}) \theta_{\text{lower}}$$
  Because `enc[1]` operates on `T / C_1` chunks (no backward pass), the EMA target forward adds negligible step overhead while stabilizing latent target trajectories and preventing norm collapse or explosion.

---

## 3. 1-Step `RecGen` Scheduled Latent Rollout (`--rec-scheduled-p`)

When `num_levels >= 2` and `rec_scheduled_p > 0.0` (e.g., `0.30`), each training step draws $u \sim \text{Uniform}[0, 1)$ deterministically from the training RNG:
- With probability $1 - p$: standard teacher-forced PHOTON forward/backward (`chunker[L]` receives $X^{(L-1)}$).
- With probability $p$:
  1. **No-grad probe:** Run `chunker[L] -> enc[L] -> shift -> conv[L] -> dec[L]` on $X^{(L-1)}$ without saving backward caches to obtain stop-gradient $\hat{X}^{(L-1)}_{\text{sg}}$.
  2. **Scheduled forward/backward:** Feed $\hat{X}^{(L-1)}_{\text{sg}}$ into `chunker[L] -> enc[L]` (with full backward caches), then complete top-down decoding (`dec[L..1]`), `lm_head`, CE/KL, and `L_rec`.
- **Strict Causality:** Because $\hat{X}_k^{(L-1)}$ depends strictly on tokens prior to level-$(L-1)$ chunk $k$, feeding $\hat{X}^{(L-1)}_{\text{sg}}[0..q_L C_L - 1]$ into `chunker[L]` preserves exact token causality across the top-level shift.
- **Zero Inference Cost:** Scheduled rollout modifies only training optimization; RFRT checkpoint format and inference graphs are 100% unchanged.

---

## 4. Symmetric Per-Token-Per-Head INT8 Global `KV` Quantization

### 4.1 Precision Policy & Memory Formula

`KvPrecision = enum { f32, i8 }` applies strictly to persistent coarse encoder caches `enc_kv[0..L-1]` in `MetalSession` (`--kv-quant <f32|i8>` on `refract generate`, default `f32`, Metal backend only):
- Bounded `O(1)` local decoder caches `dec_kv[0..L-1]` and `dec[1]` SWA ring `swa_kv` remain exact FP32 (tiny fixed footprint, high sensitivity).
- For each `(layer, pos, kv_head)` entry $x \in \mathbb{R}^{d_h}$ (separately for $K$ and $V$):
  $$s = \frac{\max_d |x_d|}{127.0}, \qquad q_d = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{x_d}{s}\right), -127, 127\right) \in \text{int8}$$
  with $s = 0, q_d = 0$ when $\max_d |x_d| = 0$.
- **Logical & Allocated Compression:**
  - FP32 per `(pos, kv_head)` K+V: $2 \cdot d_h \cdot 4$ bytes (`512 B` for $d_h = 64$).
  - INT8 per `(pos, kv_head)` K+V: $2 \cdot (d_h \cdot 1 + 4)$ bytes (`136 B` for $d_h = 64$).
  - Compression ratio: **`3.765×`** vs FP32 (`1.882×` vs FP16) for $d_h = 64$, **`3.879×`** for $d_h = 128$.

### 4.2 Metal Kernels (MSL 4.0 & 4.1)

1. **`kv_cache_append_i8_f32`:** 1 SIMD-group (`32` threads) per `(kv_head, s)` reduces `absmax` via `simd_max`, stores FP32 scale to `k_scales`/`v_scales` (`[max_seq, n_kv_heads]`), and writes symmetric INT8 values to `k_cache_i8`/`v_cache_i8` (`[max_seq, n_kv_heads, head_dim]`) directly on GPU with zero CPU round-trips.
2. **`causal_sdpa_kv_i8_f32`:** 4 SIMD-groups (`128` threads) per `(head, q_idx)` with fused on-the-fly INT8 dequantization inside online softmax (`head_dim <= 256`) and two-pass fallback (`head_dim > 256`), multiplying `simd_sum(q * float(k_i8)) * k_scale * scale` and accumulating `weight * v_scale * float(v_i8)` for both prefill and single-token decode.

### 4.3 Dual Release Compatibility

Because `enc_kv[0..L-2]` and `enc_kv[L-1]` are independent `MetalKvCache` objects, `RecGen` post-prefill release (`releaseLowerEncoders` / `releaseVisionAndLowerEncoders`) continues to physically free `enc_kv[0..L-2]` while retaining only INT8 top-level `enc_kv[L-1]` (`O(T / B)` at `~3.8×` smaller footprint) with `0` lower-encoder dispatches.

---

## 5. Verification & Empirical Falsifiability Contract

1. **INT8 KV Parity & Scaling:** CPU-vs-Metal parity `<= 1e-4` against dequantized-INT8-KV CPU reference, tight error vs FP32 KV, verified `~3.8×` `enc_kv_alloc` reduction at `T = 8,192`, `0` lower-encoder dispatches in `RecGen`, `live_buffer_count == 0`.
2. **JEPA `L_rec` & Scheduled Rollout Correctness:** Finite-difference gradient check `<= 1e-3` on `jepa-smooth-l1`, deterministic scheduled-rollout training step test (`live_buffer_count == 0`).
3. **Coarse-Prefix Long-Context Audit (`--long-eval`):** Measure `val_ppl_64`, `val_ppl_512` (`> 4 × W`), `val_ppl_512_no_coarse` (`conv[1]` zeroed on identical `T = 512` windows), and `192`-token `RecGen` drift (`> W` ring wrap) on Rung 1 vs Rung 2 and issue honest **KEEP / DROP** verdicts per sub-feature in `research/HILLCLIMB.md`.
