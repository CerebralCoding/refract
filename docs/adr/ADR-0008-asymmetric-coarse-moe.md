# ADR-0008: Asymmetric Coarse Mixture-of-Experts (MoE) in Top-Level `enc[L]` Only

- **Status:** Pruned from active runtime (strict RecGen gate failed on 5-tok cold start in Rung 9; preserved in git history c7fa770 / cd147f5 & research/HILLCLIMB.md §§13, 15)
- **Date:** 2026-12-09
- **Scope:** `PhotonConfig`, `RFRT` v2 binary schema (`FLAG_HAS_COARSE_MOE` + Section B4 `CoarseMoEHeader`), `param_count`, CPU Oracle (`forward`), CPU/Metal cached generation (`HierGen`, `HierGenMeta`, `RecGen`), custom MSL 4.0/4.1 kernels (`kernels/photon_moe.metal`, `kernels/photon_train.metal`), Sparse Upcycling & Metal distillation (`src/conversion/**`), `refract` & `refract-convert` & `refract-bench` CLIs.
- **Frozen Baseline Guarantee:** Canonical ACL 2026 PHOTON (`W = 0, loops = 1, mtp = 0, kv_quant = f32, sparse_recall_top_k = 0, lightning_indexer_dim = 0, moe_num_experts = 0`) and Rungs 1–7 (`moe_num_experts = 0`) remain 100% byte-identical and untouched.

---

## 1. Context and Motivation

On Apple Silicon unified memory (e.g., Apple M5 Max with 128 GiB UMA), autoregressive decode throughput is strictly **memory-bandwidth bound**. Conventional dense Transformers and uniform MoE models (which place MoE layers in every token-rate layer) stream active weights on **every single generated token**.

PHOTON's hierarchical recurrence (`L = 2, C = [4, 4]`) creates a unique hardware-algorithm co-design advantage:
- `dec[1]` runs every token (`1×` cadence) and must stay compact and **100% dense** to keep per-token memory bandwidth tiny.
- `dec[2]` runs every `C_1 = 4` tokens (`1/4×` cadence) and stays **100% dense**.
- `enc[1]` is physically released after prefill in `RecGen` (`0` decode invocations) and stays **100% dense**.
- **Top-level coarse encoder `enc[L]`** runs **ONLY once per $B = \prod_{l=1}^L C_l = 16$ generated tokens** (`1/16×` cadence)!

Placing fine-grained routed MoE experts (+ optional shared expert(s)) **exclusively inside `enc[L]`** scales semantic world-knowledge capacity by `3×–5×` (`4.6B–7.8B` total parameters) while amortizing MoE expert memory reads by **`1/16×` per generated token** — preserving nearly 100% of the matched-active dense decode speed on Apple Silicon!

---

## 2. Exact Mathematical Contract

Let $E = \text{moe\_num\_experts} \in [0, 256]$, $K_e = \text{moe\_top\_k} \in [0, 64]$, $S = \text{moe\_num\_shared\_experts} \in [0, 16]$, $D_{\text{exp}} = \text{moe\_intermediate\_size}$, and $\text{norm\_topk} = \text{moe\_norm\_topk\_prob} \in \{\text{false}, \text{true}\}$.

- **Disabled (`E == 0`):** Require `K_e == 0`, `S == 0`, `D_exp == 0`, `norm_topk == false`. All `enc[L]` layers use standard dense SwiGLU (`w_gate`, `w_up`, `w_down` of width `d_ff`). Zero extra parameters, memory, or dispatches.
- **Enabled (`E > 0`):** Require `1 <= K_e <= E`, `K_e <= 64`, `S <= 16`, `D_exp >= 1`. Applies **strictly** to every layer $i \in \{0, \dots, N_{\text{enc}, L} - 1\}$ of top-level encoder `enc[L]` (`lvl == num_levels - 1`); all layers in `enc[1..L-1]` and `dec[1..L]` remain 100% dense.

### 2.1 Forward Routing & FFN Computation (`enc[L]` layer $i$)

Given post-`ffn_norm` hidden states $X \in \mathbb{R}^{M \times D_L}$ ($M \ge 1$ in prefill/training, $M = 1$ in single-step decode):
1. **FP32 Router Projection & Softmax:**
   $$Z = X W_{\text{router}}^\top \in \mathbb{R}^{M \times E}, \qquad P_{m, e} = \operatorname{softmax}_e(Z_{m, \cdot})$$
   Router weights $W_{\text{router}} \in \mathbb{R}^{E \times D_L}$ are always stored and computed in exact FP32 (even under `--quant i8` / `i8-nax16`) to preserve routing determinism.
2. **Deterministic Top-$K_e$ Selection & Optional Renormalization:**
   For each row $m$, select the $K_e$ experts $e_0, \dots, e_{K_e - 1}$ with largest probabilities $P_{m, e}$, breaking exact ties deterministically by **lowest expert index**. Compute routing weights:
   $$w_{m, k} = \begin{cases} P_{m, e_k} / \sum_{j=0}^{K_e - 1} P_{m, e_j} & \text{if } \text{norm\_topk} = \text{true} \\ P_{m, e_k} & \text{if } \text{norm\_topk} = \text{false} \end{cases}$$
3. **Routed + Shared Expert SwiGLU Combination:**
   $$y_m = \sum_{k=0}^{K_e - 1} w_{m, k} \cdot \operatorname{SwiGLU}_{e_k}(x_m) + \sum_{s=0}^{S - 1} \operatorname{SwiGLU}_{\text{shared}, s}(x_m)$$
   where $\operatorname{SwiGLU}(x) = W_{\text{down}}\big(\operatorname{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)$ with hidden width $D_{\text{exp}}$.

### 2.2 Load-Balancing Auxiliary Loss & Sparse Upcycling (Training)

- **Switch/Mixtral Auxiliary Loss (`alpha_lb = 0.01`):** For each `enc[L]` layer $i$ over $M$ coarse rows:
  $$\mathcal{L}_{\text{lb}}^{(i)} = E \sum_{e=0}^{E-1} f_e \cdot \bar{P}_e, \qquad f_e = \frac{1}{M K_e} \sum_{m, k} \mathbb{1}[e_{m, k} = e], \qquad \bar{P}_e = \frac{1}{M} \sum_{m=0}^{M-1} P_{m, e}$$
  Averaged across all $N_{\text{enc}, L}$ layers, with exact analytic gradients flowing through softmax + top-$K_e$ + optional renormalization + load-balance term (`f_e` stop-grad), routed experts (zero-atomic GPU bucketing), shared experts, and upstream attention layers (verified $\le 1.5 \times 10^{-3}$ via central finite differences in `tests/rung8_test.zig`).
- **Low-Shock Sparse Upcycling (`src/conversion/init.zig`):** Converts a dense checkpoint's `enc[L]` FFN (`d_ff`) into $S$ shared experts (exact contiguous dense slices, scale `1.0`) + $E$ routed experts (evenly staggered slices across the remaining dense neuron pool, `w_down` scaled to match dense pool expectation under uniform routing + tiny Gaussian symmetry-breaking noise $\sigma = 0.002$) + seeded router `Normal(0, 0.01)`, preserving every non-`enc[L]`-FFN tensor bit-for-bit.

### 2.3 Weight Group Residency & Parameter Accounting

- **Strict `core_decode_group` Residency:** All `enc[L]` MoE tensors belong strictly to `WeightGroup.top_encoder` (`core_decode_group` on Metal, NEVER `lower_encoder_group`), so `--release-lower-encoders` releases `enc_embed` + `enc[1..L-1]` while keeping `enc[L]` MoE 100% intact.
- **Total vs. Active vs. Amortized Accounting (`src/photon/param_count.zig`, `refract inspect`):**
  - `total_params`: full resident parameters (all $E$ routed + $S$ shared experts).
  - `active_params_per_coarse_step`: parameters activated during one full coarse step ($K_e$ routed + $S$ shared experts).
  - `active_recgen_per_coarse_step`: RecGen active parameters (excluding released lower encoders).
  - `amortized_active_per_token`: RecGen active parameters amortized by each stack's true firing cadence (`1×` `dec[1]` + `lm_head`, `1/C_1` `dec[2]` + `conv[1]`, `1/(C_1 C_2)` `enc[2]` MoE active + `conv[2]` + `chunker[2]`).

---

## 3. `RFRT` v2 Binary Schema Extension (`FLAG_HAS_COARSE_MOE`)

- Section A `flags`: `FLAG_HAS_COARSE_MOE: u32 = 1 << 7` (`0x0000_0080`), allowed in `FORMAT_VERSION_V2` only (`FORMAT_VERSION_V1` rejects with `error.UnsupportedFlags`).
- Section B4 optional **24-byte `CoarseMoEHeader`**, present immediately after Section B (and optional Sections B2 `VisionHeader` / B3 `IndexerHeader` if present) iff `FLAG_HAS_COARSE_MOE` is set:
  - `+0..+4`: `moe_num_experts: u32` (`1 ..= 256`)
  - `+4..+8`: `moe_top_k: u32` (`1 ..= moe_num_experts`, `<= 64`)
  - `+8..+12`: `moe_num_shared_experts: u32` (`0 ..= 16`)
  - `+12..+16`: `moe_intermediate_size: u32` (`>= 1`)
  - `+16`: `moe_norm_topk_prob: u8` (`0` or `1`; `> 1` -> `error.InvalidMetadata`)
  - `+17..+24`: `reserved: [7]u8` (MUST be all `0x00`, else `error.NonZeroPadding`)
- `meta_size == 40 + 40 * L + (96 if VISION) + (8 if INDEXER) + (24 if COARSE_MOE)`.
- Canonical tensors for each `enc[L]` layer `i = 0 .. enc_layers - 1` (replacing `ffn.w_{gate,up,down}`, all in `WeightGroup.top_encoder`):
  - `level.{L}.encoder.layers.{i}.moe.router.weight`: `[E, D_L]`
  - For `e = 0 .. E - 1`: `level.{L}.encoder.layers.{i}.moe.experts.{e}.w_{gate,up,down}` (`[D_exp, D_L]`, `[D_exp, D_L]`, `[D_L, D_exp]`)
  - For `s = 0 .. S - 1`: `level.{L}.encoder.layers.{i}.moe.shared.{s}.w_{gate,up,down}` (`[D_exp, D_L]`, `[D_exp, D_L]`, `[D_L, D_exp]`)

---

## 4. Custom Metal 4 Inference & Training Kernels

- **`kernels/photon_moe.metal`** (compiles cleanly with BOTH `-Dmetal-std=metal4.0` and `-Dmetal-std=metal4.1`, `minos 26.0`, zero CPU/GPU sync per layer):
  - `moe_router_topk_f32`: exact FP32 router projection + softmax + deterministic lowest-index tie-break top-$K_e$ + optional renorm.
  - `moe_routed_gate_up_silu_f32`, `moe_routed_down_accum_f32`: exact FP32 parity kernels (`<= 1e-4` vs CPU oracle).
  - `moe_routed_gate_up_silu_i8_f32`, `moe_routed_down_accum_i8_f32`: M5 SIMD `packed_char4` per-row INT8 decode (`M <= 4`), streaming ONLY the $K_e$ selected experts.
  - `moe_build_expert_buckets_u32`, `moe_bucket_gate_up_silu_i8_f32`, `moe_bucket_down_i8_f32`, `moe_weighted_reduce_f32`: GPU-side expert bucketing + 4-token amortized INT8 prefill (`M > 4`).
  - Shared experts execute through the standard `LinearWeight` path (using Apple M5 NAX W8A16 in prefill under `i8-nax16`).
- **`kernels/photon_train.metal`**: 9 exact FP32 MoE forward + zero-atomic bucketed backward kernels (router softmax/top-k, load-balance & entropy stats + GPU buckets, routed gate/up/down fwd, router bwd with renorm + load-balance grad, routed `dX` and bucketed `dW`).

---

## 5. Verification & Empirical Falsifiability Contract

1. **RFRT v2 Integrity & Anti-Spoofing (`tests/rung8_test.zig`):** Standalone and combined (`SWA + Recall + Indexer + Vision + MoE`) round-trip, `refract inspect` total/active/amortized accounting, and 7 negative tamper tests.
2. **Causality, Routing & Parity (`tests/rung8_test.zig`):** Deterministic tie-breaking, future-token invariance (`0.0` diff), CPU-vs-Metal parity (`f32 <= 1e-4`, `i8`, `i8-nax16`, `kv-i8`), `RecGen` `--release-lower-encoders` (`0` lower dispatches, exact `1/16×` `moe_router_decode_dispatches` cadence), central finite-difference gradient check (`<= 1.5e-3`), and `live_buffer_count == 0`.
3. **Real Learned Upcycling A/B (`is_synthetic_fixture = false`, `research/HILLCLIMB.md` §13):** Matched `+6.13M`-token A/B on `SmolPHOTON-135M` (`Control E=0` vs `Treatment E=8, K_e=2, S=1, D_exp=512` in `enc[2]` ONLY) with honest KEEP or DROP (opt-in) verdict.
4. **Multi-Billion Synthetic Amortization Benchmark (`is_synthetic_fixture = true`, `research/HILLCLIMB.md` §13):** Live Apple M5 Max `i8-nax16` + `kv-i8` `RecGen` throughput/memory comparison across `1.52B` Matched-Active Dense, `4.59B` Coarse-MoE (`E=32`), `7.82B` Coarse-MoE (`E=64`), and `4.54B` Matched-Total Dense.
