# REFRACT — Analytical PHOTON Conversion, Phase V Specification

**Branch:** `exp/wsp`  
**Reviewed Phase IV head:** `7aee098a3e0705a958d0bc69bd194b1a93f8d553` (`8` ahead / `0` behind `main` `2f31cc4dcbdaa2f35dd21bd0b2cd59f738a9aba8`)  
**Frozen Phase V HEAD:** `9d5c8d072f667158ac510cc5ba192cee0e69b4b1` (`32` ahead / `0` behind `main`; `24` Phase V commits)  
**Date:** 2026-12-16  
**Platform:** Native Zig `0.17.1` + Metal 4 (`Apple10`, `MTL4CommandQueue`, `MTLTensor`, `bfloat16`) + Apple Accelerate (`cblas_dsyrk`/`cblas_dgemm`/`cblas_sgemm`/`cblas_dsymm`/`dpotrf_`/`dpotrs_`/`dgeqrf_`/`dorgqr_`/`dgesvd_`/`dgeev_`), `Mac17,14` Apple M5 Max (`18` CPU cores: `6` P / `12` E, `128 GiB` UMA), macOS `27.3` (Build `26C62`, SDK `27.3`)  
**Constraints:** Strictly gradient-free conversion and inference (zero backpropagation, PyTorch, or MLX); strictly 1-token-per-step decode (`load_drafter = false`, `load_mtp = false`, `max_verify_tokens = 1`); all Phase I–IV RFRTs and `phase2/3/4_ledger.jsonl` remain byte-immutable (`error.Phase4LedgerProtected`).

---

## 1. Phase V Architecture & Gate Dependency Contract (`P5-G0`–`P5-G7`)

Phase V closes Phase IV's long-context PPL gap (`+9.02%` at 4K, `+17.25%` at 16K, `+27.26%` at 128K), off-policy chat formatting (`chat` PPL `~13,180`), and `+10.95 GiB` resident weight overhead on `Qwen3.8-27B` while freezing a cryptographically bound one-shot confirmation protocol.

| Gate | Objective & Contract | Key Modules | Dependencies |
|---|---|---|---|
| **`P5-G0.1`** | Preflight hardware/Metal audit, `load_drafter = false` audit, 5-cycle lifecycle/swap stability, bit-exact (`0.000000` drift) reproduction of Phase IV baselines (`7aee098a`) | [phase5_control_manifest.json](phase5_control_manifest.json) | Phase IV head `7aee098a` |
| **`P5-G0.2`** | True two-pass rank-bounded supervised range-sketch solver (`O(f(r+p) + r^2 + rd)`) & peak-phase UMA `MemoryPlan` | [phase4_solver.zig](../../../src/conversion/phase4_solver.zig) | `P5-G0.1` |
| **`P5-G0.3`** | Unified checked INT8 KV layout (`M_i8(C)`), fail-closed `C=0`/`C=1`, race-free batched prefill writes & epoch-checked post-submit commit | [photon_runtime.zig](../../../src/metal/photon_runtime.zig), [photon_ops.metal](../../../kernels/photon_ops.metal) | `P5-G0.1` |
| **`P5-G0.4`** | Native Qwen3.8 v2 Jinja-parity chat renderer (`<think>\n\n</think>\n\n`), per-token role masks, Schema v3 corpus scaffolding & `phase5_promotion_lock.json` | [phase5_corpus.zig](../../../src/conversion/phase5_corpus.zig), [phase5_lock.zig](../../../src/conversion/phase5_lock.zig), [phase5_chat_eval.zig](../../../src/conversion/phase5_chat_eval.zig) | `P5-G0.1` |
| **`P5-G1`** | 2×2+ factorial dense/sparse prefill×decode oracle (`DD`/`SD`/`DS`/`SS`), online-softmax tiled dense SDPA, exact additive NLL decomposition, depth/length state fidelity probes | [phase5_oracle.zig](../../../src/conversion/phase5_oracle.zig), [photon_runtime.zig](../../../src/metal/photon_runtime.zig), [photon_ops.metal](../../../kernels/photon_ops.metal) | `P5-G0.3`, `P5-G0.4` |
| **`P5-G2`** | Causal microgroup frontier prefill (`HD`/`HS`), single global FP32 online softmax, `T-1` exact causal routing + multi-layer consensus (`>= 75%` prefill-gap closure) | [photon_runtime.zig](../../../src/metal/photon_runtime.zig), [photon_ops.metal](../../../kernels/photon_ops.metal) | `P5-G1` |
| **`P5-G3`** | Extrema upper-bound tree router (`U_u(q)`), matched-budget bounded cache retention (`recency_ring`/`stratified_coverage`/`causal_salience_coverage`), `demote_to_bg_summary` miss policy, 8-category × 3-stratum needle harness (`P5-G3.3`) | [photon_router_p5.zig](../../../src/metal/photon_router_p5.zig), [photon_cache_policy_p5.zig](../../../src/metal/photon_cache_policy_p5.zig), [phase5_retrieval.zig](../../../src/conversion/phase5_retrieval.zig) | `P5-G2` |
| **`P5-G4`** | Tier 1 zero-quality-risk memory ownership: SHA-256 layer aliasing (`-7.095 GiB`), 0-ULP BF16 `dec_embed` (`-2.368 GiB`), lower-encoder weight release (`-1.184 GiB`), bounded `recall_max_rows`, lazy indexer, `zero_f32` | [photon_weights.zig](../../../src/metal/photon_weights.zig), [photon_runtime.zig](../../../src/metal/photon_runtime.zig), [photon_ops.metal](../../../kernels/photon_ops.metal) | `P5-G0.3` |
| **`P5-G5`** | `G5.1`: real `Qwen3.8-27B` subspace solver proof (`-5.32 GiB` peak, `29.8×` faster edit); `G5.2`: state-aware analytical recurrent surrogates, closed-loop alternating rollout refit, 27B break-even resource accounting | [phase4_solver.zig](../../../src/conversion/phase4_solver.zig), [phase5_surrogate.zig](../../../src/conversion/phase5_surrogate.zig) | `P5-G0.2`, `P5-G1` |
| **`P5-G6`** | Nested RecGen vs HierGen stability (`64..2048` horizons, `validateNoSilentTruncation`) & closed-loop free-greedy stability | [phase5_recgen.zig](../../../src/conversion/phase5_recgen.zig) | `P5-G2`, `P5-G3`, `P5-G4` |
| **`P5-G7`** | Fresh Schema v3 sealed read-only (`0444`) confirmation store (`148` windows, `0` P1–P4 overlap), canonical `phase5_promotion_lock.json`, 240-task capability suite, paired cluster-bootstrap/Wilson/Pareto gates | [phase5_confirm_builder.zig](../../../src/conversion/phase5_confirm_builder.zig), [phase5_capability.zig](../../../src/conversion/phase5_capability.zig), [phase5_stats.zig](../../../src/conversion/phase5_stats.zig) | `P5-G0`–`P5-G6` |

---

## 2. Implemented Mathematical & Systems Specifications

### 2.1 Two-Pass Rank-Bounded Supervised Range-Sketch Solver (`phase4_solver.zig`)

`TwoPassSubspaceSolver` (`--p4-solver subspace_supervised`, `SolverBackend`: `.primal_exact`, `.subspace_supervised`, `.projected_full_primal`) solves the prior-centered ridge problem inside an orthonormal rank-$r_{\mathrm{eff}}$ subspace $U \in \mathbb{R}^{f \times r_{\mathrm{eff}}}$ ($U^\top U = I_{r_{\mathrm{eff}}}$) without ever allocating $G \in \mathbb{R}^{f \times f}$ or $C \in \mathbb{R}^{f \times d}$:

$$\min_{A \in \mathbb{R}^{r_{\mathrm{eff}} \times d}} \left\| D^{1/2}(X U A - R) \right\|_F^2 + \lambda \| U A \|_F^2, \qquad W^* = W_0 + (U A)^\top.$$

1. **Pass 1 (training rows only; zero validation-target leakage into $U$):** With deterministic SplitMix64 Rademacher sketch $\Omega \in \mathbb{R}^{d \times l}$ ($l = r + p$, default $r = 1024$, oversampling $p = 16$), accumulates in FP64:
   $$Y = \sum_j X_j^\top D_j (R_j \Omega) \in \mathbb{R}^{f \times l}, \qquad \operatorname{tr}(G_{\mathrm{tr}}) = \sum_i w_i \|x_i\|_2^2.$$
2. **Orthonormalization & rank truncation (`finalizeBasis`):** Computes thin QR $Y = Q R$ (`dgeqrf_` + `dorgqr_`) and small-matrix SVD $R = U_R \Sigma V_R^\top$ (`dgesvd_`), retaining $r_{\mathrm{eff}} = \bigl|\{i < \min(r, q) : \sigma_i > \tau_{\mathrm{rank}}\,\sigma_{\max}\}\bigr|$ (`rank_rel_tol = 1e-12`), forming $U = Q U_{R, 1:r_{\mathrm{eff}}}$, and verifying $\|U^\top U - I_{r_{\mathrm{eff}}}\|_{\max} \le 10^{-10}$ (`error.BasisNotOrthonormal`). Pass 1 buffers (`omega`, `y_col`, `r_mat`, `u_r`) are freed before Pass 2 allocations.
3. **Pass 2 (exact sequential replay on immutable train & val streams):** Projects $Z_j = X_j U$ per microbatch (`cblas_dgemm`), accumulating separate train and validation sufficient statistics $G_z = \sum_j Z_j^\top D_j Z_j \in \mathbb{R}^{r_{\mathrm{eff}} \times r_{\mathrm{eff}}}$ (`cblas_dsyrk`), $C_z = \sum_j Z_j^\top D_j R_j \in \mathbb{R}^{r_{\mathrm{eff}} \times d}$ (`cblas_dgemm`), and prior validation energies $e_{v,c} = \sum_{i \in \mathrm{val}} w_i R_{i,c}^2$.
4. **Cholesky solve, jitter ladder & per-channel validation selection:** Scales $\lambda$ via `LambdaNormalization` (`.full_trace_avg`: $\lambda = \lambda_{\mathrm{rel}}\operatorname{tr}(G_{\mathrm{tr}})/f$; `.projected_trace_avg`: $\lambda = \lambda_{\mathrm{rel}}\operatorname{tr}(G_{z,\mathrm{tr}})/r_{\mathrm{eff}}$) and solves $(G_{z,\mathrm{tr}} + \lambda I) A = C_{z,\mathrm{tr}}$ via LAPACK `dpotrf_`/`dpotrs_`. Only on `info != 0` does it step through the documented geometric jitter ladder $\{10^{-12}, 10^{-10}, 10^{-8}, 10^{-6}, 10^{-4}, 10^{-2}\} \cdot \max(\text{avg\_diag}, \max\text{diag}, 1.0)$. Per-channel validation error:
   $$E_{v,c}(a_c) = \max\!\bigl(0,\; e_{v,c} - 2 a_c^\top c_{z,v,c} + a_c^\top G_{z,\mathrm{va}} a_c\bigr)$$
   is accepted over the no-edit prior ($a_c = 0$) iff $E_{v,c} < 0.995\,e_{v,c}$ and $e_{v,c} - E_{v,c} > 10^{-12} e_{v,c} + 10^{-30}$. Output weights $W^* = W_0 + A^\top U^\top$ are folded in bounded tiles `[output_tile_cols, f]` (default `256`).
5. **Exact peak-phase `MemoryPlan`:** `SubspaceSolverMemoryPlan.estimate` and `MemoryPlan.estimate` compute the exact maximum live byte footprint across all five phases (`pass1_sketch_bytes`, `basis_orth_peak_bytes`, `pass2_replay_bytes`, `pass2_solve_bytes`, `tile_assembly_peak_bytes`) and fail closed (`error.MemoryBudgetExceeded`) before allocating if `--p4-mem-budget-gib` is exceeded.

### 2.2 Unified Checked INT8 KV Layout & Commit Safety (`photon_runtime.zig`, `photon_ops.metal`)

`MetalKvCacheLayout.compute` is the single source of truth shared by `planCompressedKvSubsystem` and `MetalKvCache.initCompactWithPrecision`. For $L_a$ active full-attention layers ($L_a = 16$ on `Qwen3.8-27B`; `0` KV slots for GDN layers), $C$ block slots of size $B$ tokens, $H_{kv}$ KV heads, and head dimension $d_h$:

$$M_{\mathrm{i8}}(C) = 2 L_a C B H_{kv} (d_h + 4)$$

bytes of raw unaligned payload (INT8 K/V plus FP32 per-token-per-head scales). `planCompressedKvForSlots` adds exact 16-byte `SLICE_ALIGN` per-layer and section offsets, 16 KiB `METAL_BUFFER_PAGE_BYTES` rounding, auxiliary GPU slot buffers (`src_slots`, `dst_slots`, `write_slots`), and host directory bytes (`CompressedKvBlockIndex.DIRECTORY_BYTES_PER_SLOT = 16` B/slot).

- **Fail-closed capacity sizing (`planCompressedKvSubsystem`):** Monotonic binary search over $C \in [0, \text{max\_ctx\_blks}]$ requiring `subsystem_allocated_bytes <= cap_bytes` and all GPU buffers `<= max_buffer_length`.
  - $C = 0$ (zero cap or cap smaller than 1 block + aux/directory): returns `slot_cap = 0`, `cap_rejected = (cap_bytes > 0)`, allocates `0` bytes.
  - $C = 1$: pins sink block `0` in slot `0` only; every block $b > 0$ maps to `null` (`SKIP_SLOT_U32 = 0xFFFFFFFF`).
  - $C \ge 2$: `slot(0) = 0`, `slot(b) = 1 + ((b - 1) mod (C - 1))` for $b \ge 1$.
- **Race-free batched prefill & post-submit commit:** `CompressedKvBlockIndex.planTileWrites` inspects contiguous tile `[blk_base, blk_base + n_blks)` without mutating the directory, emitting `SKIP_SLOT_U32` for any positive block superseded later in the same tile (`blk_end - b > C - 1`) and recording surviving writes as `PendingWrite{blk_id, slot, epoch}`. `quantize_kv_blocks_i8_f32` skips `dst_slot == 0xFFFFFFFF` or `dst_slot >= dst_slot_cap`. Directory slots advance strictly after GPU submission/completion via `commitPending`, which rejects stale writes from reset/rolled-back epochs (`pw.epoch != self.epoch`).

### 2.3 2×2+ Factorial Oracle & State Fidelity Probes (`phase5_oracle.zig`, `photon_ops.metal`)

`Phase5OracleMode` (`.none`, `.dd`, `.sd`, `.ds`, `.ss`, `.hd`, `.hs`; default `.none`) isolates prefill vs decode error on matched prompt/target windows (`resolveEffectivePrefillMode` forces `.legacy_swa` on `.dd`/`.ds`/`.sd`/`.ss` and `.causal_group_frontier` on `.hd`/`.hs`):

- **Online-softmax tiled causal dense SDPA (`causal_sdpa_dense_prefix_tiled_f32`):** Used by `DD`/`DS` to attend over `[ephemeral chunk prefix R_1 | all causal tokens 0..p]` in FP32 online softmax with zero $T \times T$ logit materialization.
- **Exact log-scale additive NLL decomposition (`computeFactorialNllDecomposition`, `DECOMPOSITION_IDENTITY_TOL = 1e-12`):**
  $$\begin{aligned}
  \Delta_{\mathrm{architecture}} &= n_{DD} - n_{\mathrm{native}}, & \Delta_{\mathrm{prefill}} &= n_{SD} - n_{DD}, \\
  \Delta_{\mathrm{dec}} &= n_{DS} - n_{DD}, & \Delta_{\mathrm{int}} &= n_{SS} - n_{SD} - n_{DS} + n_{DD},
  \end{aligned}$$
  verifying $n_{SS} - n_{\mathrm{native}} \equiv \Delta_{\mathrm{architecture}} + \Delta_{\mathrm{prefill}} + \Delta_{\mathrm{dec}} + \Delta_{\mathrm{int}}$ per window, equal-weight mean, and token-pooled aggregate, with paired bootstrap 95% CIs (`--p5-bootstrap-resamples`) mapped to relative PPL only at reporting time via $100(\exp(\Delta) - 1)\%$.
- **State fidelity probes (`MetalStateProbe`):** Compares `DD` vs `SD` (or `DD` vs `HD`) across probe layers and positions (`computeTensorFidelity`, `computePerHeadFidelityContiguous`, `computePerHeadFidelityStrided`) for GDN conv/SSM states, full-attention K/V, context outputs, and logits (relative $L_2$, cosine, norm ratio, max abs error, RMS error, logit KL, argmax match, `accumulates_with_depth`, `accumulates_with_length`).

### 2.4 Causal Group Frontier Prefill & Exact `T-1` Routing (`photon_runtime.zig`, `photon_ops.metal`)

`Phase5PrefillMode` (`.legacy_swa`, `.causal_group_frontier`, `.causal_row_reference`) eliminates SWA-only prefill state starvation while remaining strictly causal:

- **Absolute microgroup boundary arithmetic (`computeCausalGroupBounds`):** Partitioning prefill into absolute groups $g = [a, b)$ of length $Q \in \{1, 16, 32, 64, 128\}$ ($a = kQ$, `Q = 1` for `.causal_row_reference`):
  $$h = B \left\lfloor \frac{\max(0, a - W)}{B} \right\rfloor, \qquad E = \frac{h}{B} < \frac{a}{B}.$$
  Every query $t \in [a, b)$ attends over: (1) ephemeral chunk prefix $R_1$, (2) up to $K$ exact recalled blocks from already-committed $[0, h)$ (`selectCausalGroupExactBlocks`, pinning `[0 .. p5_pin_sink_blocks)`), (3) exact local bridge + causal in-group tokens $[h, t]$, and (4) a strictly disjoint hierarchical background summary frontier covering $[0, E) \setminus \text{resident\_exact}$ exactly once (`buildDisjointBgFrontier`).
- **Single global FP32 online softmax (`causal_sdpa_group_frontier_f32`):** Normalizes all four key regions inside one FP32 online-softmax pass per query head with additive $\log w_u$ bias on summary nodes (`bg_log_w`), guaranteeing zero double-counting and zero future leakage.
- **Exact `T-1` causal question routing & multi-layer consensus:** When finalizing prompt logits (`finalize_logits == true`), token `T-1` executes as a 1-token exact-query step (`exact_token_route = true`, `eff_q = 1`) with isolated per-layer frontier buffers (preserving mid-group `appendTokens` continuity). Full-attention layer selections are combined deterministically via `selectConsensusBlocksByVotes` (pinning sink blocks, breaking vote ties by smaller `blk_id`) to seed decode recall.
- **Cache-miss policy (`CompressedKvMissPolicy`):** `SessionConfig.effectiveCompressedKvMissPolicy` defaults to `.demote_to_bg_summary` whenever any Phase V mode is active (`phase5_prefill_mode != .legacy_swa`, `phase5_oracle_mode.usesCausalHierPrefill()`, `p5_router_mode != .legacy`, or `p5_cache_policy != .recency_ring`), preserving `.stateless_halo_fallback` only for legacy Phase IV compatibility. `filterResidentForBgDemotion` passes **only** cache-resident exact blocks as exclusions to the disjoint background frontier builder, so evicted blocks stay covered strictly once in `bg_summary_kv` with `0` stateless-halo fallbacks (`fb = 0`).

### 2.5 Extrema Upper-Bound Tree Router & Bounded Cache Retention (`photon_router_p5.zig`, `photon_cache_policy_p5.zig`)

- **Variable-height summary tree (`ExtremaSummaryTree`, fanout `16`):** Maintains post-RoPE per-coordinate $(k_{u,\min}, k_{u,\max})$ and exact token-weighted $(\mu_{k,u}, \mu_{v,u})$ (`exactWeightedMerge`) across full blocks and partial tails.
- **Strict upper bound & Jensen lower bound (`scoreNodeHead`, `scale = 1/\sqrt{d_h}`):**
  $$U_u(q) = \frac{1}{\sqrt{d_h}} \sum_{j=1}^{d_h} \max\!\bigl(q_j k_{u,\min,j},\; q_j k_{u,\max,j}\bigr) + \delta(\varepsilon_q), \qquad L_u(q) = \frac{1}{\sqrt{d_h}} q^\top \mu_{k,u},$$
  with `QuantBoundMode` (`.exact_f32`: $\delta = 0$; `.strict_coord_margin`: $\delta = \frac{\varepsilon_q}{\sqrt{d_h}}\|q\|_1$; `.strict_logit_margin`: $\delta = \varepsilon_q$; `.heuristic_quantized`: non-strict), `HeadAggregation` (`.max_head`, `.mean_head`, `.lse_head`), log upper/lower masses $\log n_u + U_u(q)$ and $\log n_u + L_u(q)$, and log mass gap $\log\!\bigl(n_u(e^{U_u} - e^{L_u})\bigr)$.
- **Causal query pool & best-first disjoint frontier (`CausalQueryPool`, `refineDisjointFrontier`):** Supports `ScoringPolicy` (`.single_query_extrema`, `.mean_key_centroid`, `.pool_max_extrema`, `.pool_lse_extrema`, `.mass_upper_bound`, `.peak_needle_bound`, `.two_stage_rerank`) and `PriorityMetric` (`.score`, `.mass_upper_bound`, `.upper_lower_mass_gap`, `.logit_uncertainty`) over strictly causal recent queries $Q_t$ (`step_id <= max_query_step`). Starts from the minimal causal full-subtree cover (`buildInitialCanonicalCoverRec`), expands nodes atomically in a deterministic max-heap (`priority`, `blk_start`, `level`) under hard `(V_max, K_max, M_max)` budgets, and optionally stops adaptively when $Z_{F,\mathrm{ub}} / (Z_E + Z_{F,\mathrm{ub}}) \le \tau$ using exact block $\log Z$ or conservative Jensen lower bound $\log n_b + L_b(q)$.
- **Matched-budget bounded cache retention (`HistoricalCacheDirectory`):** Partitions historical slot cap $C = S_{\mathrm{pin}} + S_{\mathrm{rec}} + S_{\mathrm{sal}}$ strictly separate from mandatory local SWA blocks (`CacheBudget.autoPartition`):
  - `recency_ring`: $S_{\mathrm{rec}} = C - S_{\mathrm{pin}}$, $S_{\mathrm{sal}} = 0$.
  - `stratified_coverage`: splits $C - S_{\mathrm{pin}}$ evenly (`50%` recent ring, `50%` logarithmic coarse-stratified coverage across history).
  - `causal_salience_coverage`: `1/3` recent ring + `2/3` split between protected reserved coverage slots (`>= 1`, never stolen by salience) and exponentially decayed causal salience (`salience_decay = 0.85`, `salience_admit_threshold = 0.05`, `salience_evict_margin = 1e-5`). Tracks 7 logarithmic distance buckets `[0,1), [1,4), ..., [1024, +inf)`.

### 2.6 Tier 1 Zero-Quality-Risk Memory Ownership (`photon_weights.zig`, `photon_runtime.zig`, `photon_ops.metal`)

On `Qwen3.8-27B` `full64` (`37.103 GiB` on-disk RFRT vs `26.256 GiB` loaded Native backbone), `98.15%` (`10.647 GiB`) of the `+10.847 GiB` weight gap is eliminated with **0-ULP / bit-exact** quality parity on existing RFRTs:

| Optimization | Mechanism / Symbols | Savings (`full64`) | Quality Delta |
|---|---|---:|---|
| **Load-time SHA-256 layer aliasing** | `UploadOptions.dedup_identical_layers = true`, `LayerOffsets.aliased_in_core`, `MetalStackSlices.layerBuffer`: verifies SHA-256 + dtype + shape + quant metadata + byte equality and aliases `enc[1]` (4L), `enc[2]` (12L), `dec[2]` (4L) into `dec[1]` (20L = 265 tensors) | **`-7.095 GiB`** | `0.000` (bit-exact) |
| **0-ULP lossless BF16 `dec_embed`** | `isZeroPaddedBf16Bytes`, `packF32ToBf16Lossless` (fails closed with `error.LossyBf16Conversion` if any low-16 bit `!= 0`), Metal `embed_lookup_bf16` / `embed_lookup_batched_bf16` (`uint(v) << 16`) | **`-2.368 GiB`** | `0.000` (0-ULP) |
| **Lower-encoder weight release** | `--p5-release-lower-enc-weights` / `weights.releaseLowerEncoders()`: releases `enc_embed.weight` (`[248320, 1280] f32`) during `rec_gen` (`lower_enc_disp == 0`) | **`-1.184 GiB`** | `0.000` (never read) |
| **Bounded `recall_max_rows` & slot moves** | Bounds `decode_arena` `recall_max_rows = (halo_blocks + 1) * B` (`32` vs `2KB = 512`) under `compressed_kv_int8`; `planRecallSlotMoves` rearranges reused recall slots with 1-block scratch | **`-0.235 GiB`** (`K=16`) | `0.000` (exact) |
| **Lazy indexer & in-place `zero_f32`** | `usesLightningIndexerForConfig` skips unused `indexer_k_buf`/`indexer_q`/`recall_scores_readback`; Metal `zero_f32` removes `gdn_zero_buf` | **`-0.012 GiB`** | `0.000` (unused) |

### 2.7 State-Aware Analytical Recurrent Surrogates (`phase5_surrogate.zig`)

Designed for strictly gradient-free GDN layer-pruning compensation (`SequenceDataset` with zero state resets at every `doc_offsets[i]`, fit-only `FeatureScaler`, fit-only streaming randomized SVD state sketch `StateSketchProjector.StreamingSvdBuilder`, and 10 log-spaced horizon buckets `computeLogHorizonWeights`):

- **`LinearStateSurrogate` (`linear_state`):** $z_t = A z_{t-1} + B \phi_t$, $\hat{r}_t = C z_t + D \phi_t$. Computes exact spectral radius $\rho(A)$ (`dgeev_`) AND finite-horizon operator norms $\max_{1 \le k \le H}\|A^k\|_2$ (`dgesvd_`, `analyzeMatrixStability`) to detect non-normal transient blowup, applying SVD spectral-norm projection (`projectSpectralNormSvd`) to enforce $\|A\|_2 \le \rho_{\max} < 1$.
- **`DecayBankSurrogate` (`causal_decay_bank`):** $\alpha_t = \mathrm{clamp}(\sigma(b_{\mathrm{bank}} + W_g u_t), \alpha_{\min}, \alpha_{\max})$, $z_t = \mathrm{diag}(\alpha_t) z_{t-1} + B \phi_t$ — unconditionally contractive ($\|\mathrm{diag}(\alpha_t)\|_2 \le \alpha_{\max} < 1$).
- **`CompactGdnShadow` (`compact_gdn_shadow`, $r_k, r_v \in \{16, 32, 64, 128\}$):** $\tilde{k}_t = \mathrm{norm}(P_k \phi_t)$, $\tilde{q}_t = \mathrm{norm}(P_q \phi_t)$, $\tilde{v}_t = P_v \phi_t$ (`ShadowProjectionMode`: `.fixed_orthogonal` or `.analytical_fit` via supervised SVD of $X_{\mathrm{fit}}^\top Y_{\mathrm{fit}}$),
  $$\tilde{S}_t = \tilde{\alpha}_t \tilde{S}_{t-1} + \tilde{\beta}_t \bigl(\tilde{v}_t - \tilde{\alpha}_t \tilde{S}_{t-1} \tilde{k}_t\bigr)\tilde{k}_t^\top, \qquad \hat{r}_t = C (\tilde{S}_t \tilde{q}_t) + D \phi_t.$$
- **Closed-loop alternating forward-only rollout refit (`MAX_CLOSED_LOOP_ITERS = 3`, zero BPTT):** Rolls out candidate states on train/val, refits transition/input against teacher sketches with trust-region prior scaling (`4×` on rejection), refits readout `[C, D]` on candidate rollout states with per-channel no-edit fallback, and accepts only when held-out horizon-weighted MSE improves without tail blowup.
- **27B break-even resource accounting (`Qwen38Gdn27BReference`, `computeSurrogateCostReport`):** Compares exact INT8/FP32 parameter bytes, FP32 state bytes, and decode bandwidth against 1 deleted `Qwen3.8-27B` GDN layer (`383.67 MiB` weights, `3.0 MiB` FP32 state, `W + 2S` bandwidth), emitting `.keep_candidate` or `.drop_exceeds_cost_budget`.

### 2.8 Native Qwen3.8 v2 Chat, Schema v3 Sealed Corpus, Promotion Lock & Statistical Gates

- **Qwen3.8 v2 native chat & dual role-mask scoring (`phase5_corpus.zig`):** `formatQwen38ChatWithSpans` (`chat_format_version = "qwen38_native_jinja_v2"`) matches `chat_template.jinja` byte-for-byte (`verifyParityAgainstJinjaTemplate`), emitting `<think>\n\n</think>\n\n` for non-thinking assistant turns (verified 509× assistant-only PPL drop `4826.03 -> 9.48` on Native 27B in `P5-G0.4`). Every token carries a `ChatTokenRole` byte in `role_masks.bin` (`0..8`: `ordinary_content`, `template_control`, `system_content`, `user_content`, `assistant_thinking`, `assistant_content`, `assistant_eos`, `separator`, `padding`) supporting dual scoring: **Full-Transcript** (`!= .separator && != .padding`) and **Assistant-Content-Only** (`== .assistant_content`, plus `.assistant_eos` if `--p5-include-assistant-eos`).
- **Fresh Schema v3 sealed confirmation store (`phase5_confirm_builder.zig`, `docs/experiments/wsp/phase5_corpus_manifest.json`):** Built strictly CPU-only into read-only (`0444`) `zig-out/phase5-confirm/` (`split_seed = "refract-phase5-split-v1-20261216"`, `19,668` fresh docs / `60,091,811` tokens; `3,258` confirmation docs across 6 domains). `auditZeroPriorOverlap` verifies `0` shared doc IDs, group keys, norm hashes, and 13-token shingles across all `148` confirmation windows against all `24,767` prior P1–P4 documents (`12,297,182` shingles indexed). Contains 6 suites (`legacy_1k`: 36w `64+1024`, `true_1k`: 36w `1024+512`, `4k`: 36w `3072+1024`, `16k`: 24w `15360+512`, `32k`: 12w `31744+512`, `128k`: 4w `130816+256`; zero short-doc packing in `16k`/`32k`/`128k`).
- **Canonical promotion lock (`phase5_lock.zig`, [phase5_promotion_lock.json](phase5_promotion_lock.json)):** `PromotionLockSpec` (`schema_version = 1`) cryptographically binds `build_git_sha`, `build_flags`, `binary_sha256`, Native & Candidate RFRT **full-file AND manifest** SHA-256s (`computeRfrtIdentity`), tokenizer/config/template SHA-256s, `dev_selection_criterion`, sealed corpus hashes (`source_manifest`, `confirm_manifest`, `tokens_bin`, `role_masks_bin`), all 6 `required_suites` (`require_full_suite = true`), full `OperatingPointLock` (`load_drafter = false` invariant), `expected_run_id` (allowing exact or `<expected_run_id>:<suffix>` while enforcing exact `run_id` uniqueness in the ledger), `expected_ledger_path`, and self-verifying `canonical_sha256` (`a63d783150054bca38df735e0aaf531ae12fe1bc765f983eb5090349d6bfb2ce`).
- **Statistical & retrieval/RecGen/capability gates (`phase5_stats.zig`, `phase5_retrieval.zig`, `phase5_recgen.zig`, `phase5_capability.zig`):**
  - `evaluatePairedNll`: deterministic SplitMix64 group-cluster bootstrap (`10,000` replicates, never treating tokens as independent) over micro and equal-domain-weight log-scale macro NLL (never averaging raw PPL); one-sided $\alpha = 0.05$ non-inferiority vs $\log(1.05)$ (`+5%`) and $\log(1.01)$ (`+1%`).
  - `wilson95Ci` ($z = 1.959963984540054$), `evaluatePairedBinaryAccuracy` (`C - N` pp), `evaluateRetrievalRecall` (`RecBlk@K` and $1[R \subseteq S]$ over 8 needle categories × 3 distance strata, `>= 100` confirmation trials), `evaluateIntersectionUnionGate` (every required component must pass), and 4-axis `(prefill_s, decode_s_per_tok, peak_phys_gib, quality_loss_nats)` Pareto dominance/tradeoff classifier (`compareCandidateToReference`, `buildParetoFrontier`).
  - `phase5_recgen.zig`: nested horizons (`64,256,512,1024,2048`), `validateNoSilentTruncation`, and closed-loop free-greedy stability.
  - `phase5_capability.zig`: 240 deterministic tasks (`60` each across `math`, `instruction_following`, `code_reasoning`, `grounded_qa`).

---

## 3. Frozen Operating Point (`OP-P5-Bal`) & CLI / Mode / Config Matrix

### 3.1 Frozen Primary Operating Point (`OP-P5-Bal`)

Bound in [phase5_promotion_lock.json](phase5_promotion_lock.json) (`canonical_sha256 = a63d783150054bca38df735e0aaf531ae12fe1bc765f983eb5090349d6bfb2ce`, selected strictly on `dev` before opening sealed confirmation):

| Parameter | Frozen Value | Parameter | Frozen Value |
|---|---|---|---|
| Candidate RFRT | `exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt` | `recall_repr_mode` | `compressed_kv_int8` (`1024 MiB`) |
| Native Control RFRT | `qwen38-27b-p3-256k-hint8.rfrt` (`kv=f32` paired `<=16K`; `kv=i8` at `32K/128K`) | `p5_cache_policy` | `stratified_coverage` |
| `prefill_mode` / `p5_group_q` | `causal_group_frontier` / `64` | `p5_miss_policy` | `demote_to_bg_summary` |
| `decode_mode` / `recgen_cadence` | `rec_gen` / `4` | `release_lower_enc_weights` | `true` |
| `swa_window` / `block_size` / `recall_k` | `512` / `16` / `32` | `use_fused_hint8_decode` | `true` (`hint8_pc`) |
| `router_mode` / `p5_router_mode` / `refresh` | `mean_key_q` / `legacy` / `1` (`inv_temp=1.0`, `min_layer_frac=0.5`) | `load_drafter` / `seed` | `false` / `42` |
| `bg_mode` / `bg_adaptive_top_m` / `bias` | `hier_adaptive` / `64` / `0.0` | `measurement_mode` | `direct_monotonic` |

### 3.2 `--phase5-mode` & Phase V CLI Flag Matrix (`src/conversion/cli.zig`)

| `--phase5-mode` Value | Gate | Purpose |
|---|---|---|
| `g1_oracle` | `P5-G1` | 2×2 factorial dense/sparse oracle (`DD`/`SD`/`DS`/`SS` vs Native) + state fidelity probes |
| `g2_oracle` | `P5-G2` | 2×2+ factorial oracle adding causal hierarchical prefill cells (`HD`/`HS`) + prefill-closure check |
| `build_chat_sanity` | `P5-G0.4` | Builds fresh OASST1 v2-native vs v1-legacy matched chat sanity manifests |
| `chat_sanity_eval` | `P5-G0.4` | Evaluates dual-masked assistant-only & full-transcript NLL on v2 vs v1 chat sanity manifests |
| `g3_needles` | `P5-G3.3` | 8-category × 3-stratum needle retrieval (`int8_cached`, `exact_kv` controlled trace, `summary_only`) |
| `g6_recgen` | `P5-G6` | Nested RecGen vs HierGen stability (`64..2048` horizons) + closed-loop free-greedy stability |
| `build_confirm_corpus` | `P5-G7.1` | Fresh HF acquisition + Schema v3 sealed read-only (`0444`) confirmation store + zero-overlap audit |
| `generate_promotion_lock` | `P5-G7.2` | Generates & hashes canonical `phase5_promotion_lock.json` binding binary, RFRTs, corpus, and OP |
| `g7_capability` | `P5-G7` | 240-task deterministic paired capability suite (`math`, `instruction_following`, `code_reasoning`, `grounded_qa`) |

| Flag | Type / Values | Default | Scope |
|---|---|---|---|
| `--p5-prefill-mode` | `legacy_swa \| causal_group_frontier \| causal_row_reference` | `legacy_swa` | `G2`/`G3`/`G6`/`G7`/`g2_eval` |
| `--p5-group-q` | `1 \| 16 \| 32 \| 64 \| 128` | `32` | `causal_group_frontier` |
| `--p5-swa-w` | `u32 > 0` (also falls back to explicit `--swa-window`) | `null` (model `W`) | Runtime SWA override |
| `--p5-pin-sink-blocks` | `u32` | `1` | Causal prefill / consensus |
| `--p5-router-mode` | `legacy \| extrema \| pool_max_extrema \| pool_lse_extrema \| two_stage_rerank` | `legacy` | `P5-G3` extrema router |
| `--p5-cache-policy` | `recency_ring \| stratified_coverage \| causal_salience_coverage` | `recency_ring` | `P5-G3` bounded KV cache |
| `--p5-miss-policy` | `demote_to_bg \| demote_to_bg_summary \| stateless_halo \| stateless_halo_fallback` | auto (`demote_to_bg` for P5) | `compressed_kv_int8` miss |
| `--p5-max-visits` / `--p5-max-bg-nodes` / `--p5-query-pool-len` | `u32 > 0` | `256` / `64` / `8` | `P5-G3` router budgets |
| `--p5-adaptive-k-min` / `--p5-adaptive-k-max` / `--p5-adaptive-mass-thresh` | `u32` / `u32` / `f32` | `0` / `0` / `0.0` | `P5-G3` adaptive-$K$ |
| `--p5-release-lower-enc-weights` | bool flag | `false` | `P5-G4` Tier 1 release |
| `--p5-gen-mode` / `--p5-include-g2` | `rec_gen \| hier_gen \| both` / bool | `rec_gen` / `false` | `g1_oracle` / `g2_oracle` |
| `--p5-state-fidelity-windows` / `--p5-probe-layers` | `usize` / CSV | `1` / auto | `G1`/`G2` fidelity probes |
| `--p5-bootstrap-resamples` | `usize` | `2000` (oracle) / `10000` (stats) | Paired bootstrap CIs |
| `--p5-include-assistant-eos` | bool flag | `false` | Dual role-mask scoring |
| `--p5-needle-trials` / `--p5-needle-prompt-len` / `--p5-needle-max-new` / `--p5-repr-ablation` / `--p5-no-controlled-trace` | `usize` / `usize` / `usize` / `single_op \| all_controlled \| exact_kv \| int8_cached \| summary_only` / bool | `24` / `2048` / `24` / `single_op` / `false` | `g3_needles` |
| `--p5-recgen-horizons` / `--p5-free-greedy-max-new` / `--p5-free-greedy-windows` | CSV / `usize` / `usize` | `64,256,512,1024,2048` / `256` / `4` | `g6_recgen` |
| `--p5-confirm-out-dir` / `--p5-confirm-fresh-acq-dir` / `--p5-confirm-acquire-fresh` / `--p5-confirm-inventory-only` / `--p5-confirm-no-seal` | path / path / bool / bool / bool | `zig-out/phase5-confirm` / `null` / `false` / `false` / `false` | `build_confirm_corpus` |
| `--p5-promotion-lock` / `--p5-lock-out` / `--p5-binary-path` / `--p5-build-git-sha` / `--p5-build-flags` / `--p5-dev-criterion` / `--p5-source-manifest` / `--tokenizer-json` / `--p5-chat-template` / `--p5-required-suites` / `--p5-measurement-mode` | path / string | — (`direct_monotonic`) | Lock generation & strict G7 verification |

---

## 4. Reproducible Gate Commands (`G0`–`G7`)

All commands below assume the frozen binary `zig-out/bin/refract-convert-p5-final` built via `zig build convert -Doptimize=ReleaseFast` at `9d5c8d072f667158ac510cc5ba192cee0e69b4b1` (SHA-256 `90202da6fbca59c86c59b9351403169953735821b74a48d062ecf0d761bdd5f5`).

```sh
# G0–G7 Integrated Unit & Live Metal GPU Suite (75/75 PASS)
zig build test -Dtest-filter=AWSP-P5 --summary all

# G0.1 Historical Baseline Reproduction (27B WT2 1K, 5x)
zig-out/bin/refract-convert-p4-baseline --phase3-mode g4_bench --partition wt2_dev_reg \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt \
  --prompt-len 64 --cont-len 1024 --bench-repeats 5 \
  --run-id p5_g01_27b_native_wt2_1k_5x --ledger-out zig-out/phase5_preflight_ledger.jsonl

# G0.4 Chat Sanity (v2 native vs v1 legacy, Native 27B)
zig-out/bin/refract-convert-p5-final --phase5-mode build_chat_sanity \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-base-dir zig-out/hf-cache/refract-phase4
zig-out/bin/refract-convert-p5-final --phase5-mode chat_sanity_eval \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt \
  --run-id p5_g04_chat_sanity --ledger-out docs/experiments/wsp/phase5_ledger.jsonl

# G1 / G2 Factorial Oracle + State Fidelity (dev 16k; use g2_oracle for HD/HS)
zig-out/bin/refract-convert-p5-final --phase5-mode g2_oracle \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-base-dir zig-out/hf-cache/refract-phase4 \
  --p4-manifest zig-out/hf-cache/refract-phase4/manifests/dev_manifest.json \
  --p4-suite 16k --p4-eval-limit 4 --max-context 16384 \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p5-group-q 32 --router-mode mean_key_q --sparse-recall-k 16 --router-refresh 16 \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 32 --p4-recall-repr compressed_kv_int8 \
  --p4-kv-cap-mib 1024 --fused-hint8 --p5-state-fidelity-windows 1 \
  --run-id p5_g2_oracle_dev16k --ledger-out docs/experiments/wsp/phase5_ledger.jsonl

# G3.3 Needle Retrieval (OP-P5-Bal, 24 dev or >=100 confirm trials)
zig-out/bin/refract-convert-p5-final --phase5-mode g3_needles \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p5-needle-trials 24 --p5-needle-prompt-len 15360 --max-context 16384 \
  --p5-prefill-mode causal_group_frontier --p5-group-q 64 --p5-swa-w 512 \
  --router-mode mean_key_q --sparse-recall-k 32 --router-refresh 1 \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --p4-recall-repr compressed_kv_int8 \
  --p4-kv-cap-mib 1024 --p5-cache-policy stratified_coverage --p5-miss-policy demote_to_bg_summary \
  --p5-release-lower-enc-weights --fused-hint8 \
  --run-id p5_g33_dev16k_bal --ledger-out docs/experiments/wsp/phase5_ledger.jsonl

# G5.1 Two-Pass Subspace Solver Proof (real Qwen3.8-27B, L10 pruned, no export)
zig-out/bin/refract-convert-p5-final --phase4-mode g1_compile \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-base-dir zig-out/hf-cache/refract-phase4 \
  --p4-fit-tier diverse_2048 --p4-val-tier dev_act_val_4096 \
  --p4-solver subspace_supervised --p4-subspace-rank 1024 \
  --prune-layers 10 --compile-mode absorb_prev_wdown --no-export \
  --run-id p5_g51_27b_subspace_r1024 --ledger-out docs/experiments/wsp/phase5_ledger.jsonl

# G6 Nested RecGen vs HierGen + Free-Greedy Stability (OP-P5-Bal)
zig-out/bin/refract-convert-p5-final --phase5-mode g6_recgen \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-base-dir zig-out/hf-cache/refract-phase4 \
  --p4-manifest zig-out/hf-cache/refract-phase4/manifests/dev_manifest.json \
  --p4-suite 16k --p4-eval-limit 4 --max-context 16384 \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p5-prefill-mode causal_group_frontier --p5-group-q 64 --p5-swa-w 512 \
  --router-mode mean_key_q --sparse-recall-k 32 --router-refresh 1 \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --p4-recall-repr compressed_kv_int8 \
  --p4-kv-cap-mib 1024 --p5-cache-policy stratified_coverage --p5-miss-policy demote_to_bg_summary \
  --p5-release-lower-enc-weights --fused-hint8 \
  --run-id p5_g6_dev16k_bal --ledger-out docs/experiments/wsp/phase5_ledger.jsonl

# G7.1 Build Sealed Confirmation Corpus (CPU-only)
zig-out/bin/refract-convert-p5-final --phase5-mode build_confirm_corpus \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-base-dir zig-out/hf-cache/refract-phase4 \
  --p5-confirm-fresh-acq-dir zig-out/hf-cache/refract-phase5/acquisition \
  --p5-confirm-acquire-fresh --p5-confirm-out-dir zig-out/phase5-confirm

# G7.2 Generate Canonical Promotion Lock
zig-out/bin/refract-convert-p5-final --phase5-mode generate_promotion_lock \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B \
  --p4-manifest zig-out/phase5-confirm/confirm_manifest.json \
  --p5-source-manifest zig-out/phase5-confirm/sources.json \
  --p5-lock-out docs/experiments/wsp/phase5_promotion_lock.json \
  --p5-binary-path zig-out/bin/refract-convert-p5-final \
  --p5-build-git-sha 9d5c8d072f667158ac510cc5ba192cee0e69b4b1 \
  --p5-build-flags "-Doptimize=ReleaseFast" \
  --p5-dev-criterion "OP-P5-Bal selected strictly on dev (4K +0.44%, 16K +4.03%, 32K +3.83%, 128K +3.37%, needles 70/72 97.2%, RecGen PASS 1K/4K/16K, 128K memory < Native i8)" \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p5-prefill-mode causal_group_frontier --p5-group-q 64 --p5-swa-w 512 \
  --router-mode mean_key_q --sparse-recall-k 32 --router-refresh 1 \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --p4-recall-repr compressed_kv_int8 \
  --p4-kv-cap-mib 1024 --p5-cache-policy stratified_coverage --p5-miss-policy demote_to_bg_summary \
  --p5-release-lower-enc-weights --fused-hint8 \
  --run-id p5_g7_confirm --ledger-out docs/experiments/wsp/phase5_ledger.jsonl

# G7.3 One-Shot Locked Confirmation (example: 16k suite; repeat per bound suite + g7_capability)
zig-out/bin/refract-convert-p5-final --phase4-mode g2_eval \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-base-dir zig-out/phase5-confirm \
  --p4-manifest zig-out/phase5-confirm/confirm_manifest.json --allow-confirmation \
  --p5-source-manifest zig-out/phase5-confirm/sources.json \
  --p5-promotion-lock docs/experiments/wsp/phase5_promotion_lock.json \
  --p5-binary-path zig-out/bin/refract-convert-p5-final \
  --p5-build-git-sha 9d5c8d072f667158ac510cc5ba192cee0e69b4b1 \
  --p5-build-flags "-Doptimize=ReleaseFast" \
  --p5-dev-criterion "OP-P5-Bal selected strictly on dev (4K +0.44%, 16K +4.03%, 32K +3.83%, 128K +3.37%, needles 70/72 97.2%, RecGen PASS 1K/4K/16K, 128K memory < Native i8)" \
  --p4-suite 16k --max-context 16384 \
  --native-hint8-rfrt zig-out/models/qwen38-27b-p3-256k-hint8.rfrt \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --p5-prefill-mode causal_group_frontier --p5-group-q 64 --p5-swa-w 512 \
  --router-mode mean_key_q --sparse-recall-k 32 --router-refresh 1 \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 64 --p4-recall-repr compressed_kv_int8 \
  --p4-kv-cap-mib 1024 --p5-cache-policy stratified_coverage --p5-miss-policy demote_to_bg_summary \
  --p5-release-lower-enc-weights --fused-hint8 \
  --run-id p5_g7_confirm:16k --ledger-out docs/experiments/wsp/phase5_ledger.jsonl
```

---

## 5. Versioning, Backwards Compatibility & Known Limitations

- **Backwards compatibility:** Every Phase V runtime switch (`phase5_oracle_mode`, `phase5_prefill_mode`, `p5_router_mode`, `p5_cache_policy`, `p5_release_lower_enc_weights`) defaults to Phase IV production behavior. Tier 1 weight optimizations (layer aliasing and 0-ULP BF16 `dec_embed`) operate strictly at load time on existing Phase III/IV RFRT files with zero checkpoint re-export and `0.000000` quality drift. Schema v2 (`refract-phase4/`) and Schema v3 (`phase5-confirm/`) coexist cleanly, and historical `phase2/3/4_ledger.jsonl` remain write-protected.
- **Known limitations:**
  1. *Long-context domain coverage:* Because short-doc packing is forbidden at `>= 16K`, sealed `16k` (24w) and `32k` (12w) cover 3 domains (`dolma_prose`, `code`, `multilingual`), and `128k` (4w) covers contiguous `code` documents only (`4k` uses 6 packed `chat` windows with `.separator` tokens masked out).
  2. *Promoted router mode vs extrema-tree router:* `OP-P5-Bal` freezes `p5_router_mode = legacy` (`mean_key_q` with `router_refresh = 1`, `W = 512`, `K = 32`, `M = 64`), which met all `dev` PPL (`+0.44%`–`+4.03%`) and needle (`70/72 = 97.2%`) targets at `~0.8 ms/tok` overhead. The extrema upper-bound router (`photon_router_p5.zig`) remains opt-in via `--p5-router-mode`.
  3. *Native 32K/128K KV precision:* `phase5_promotion_lock.json` binds `native_kv_precision = "f32"` for paired `<= 16K` confirmation; Native `32K`/`128K` controls are evaluated separately with `--p4-native-kv-i8` to remain within UMA memory and wall-clock bounds.
  4. *Lower-encoder release scope:* `--p5-release-lower-enc-weights` frees `enc_embed` (`1.184 GiB`) once prefill completes in `rec_gen` decode (`lower_enc_disp == 0`); multi-window loops that re-prefill retain or reload `enc_embed` per session.
  5. *Recurrent surrogate deployment:* Because unpruned `full64` exhibited negligible `delta_architecture` (`<= +0.28%` up to 16K), `phase5_surrogate.zig` (`P5-G5.2`) is validated analytically and in unit/trajectory tests rather than wired into the `full64` confirmation checkpoint.
