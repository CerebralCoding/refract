# REFRACT — Analytical PHOTON Conversion, Phase IV Specification

**Branch:** `exp/wsp`  
**Reviewed Phase IV base:** `dcde24b5092539b2fc50e940b213ea22630d6735` (7 commits ahead of `main` `2f31cc4dcbdaa2f35dd21bd0b2cd59f738a9aba8`, 0 behind)  
**Date:** 2026-12-15 / 2026-12-16  
**Platform:** Native Zig `0.17.1` + Metal 4 + Apple Accelerate (`cblas_dsyrk`/`cblas_dgemm`/`cblas_sgemm`/`dpotrf_`/`dpotrs_`), Apple M5 Max (`128 GiB` UMA), macOS `27.3` (Build `26C62`, SDK `27.3`)  
**Constraint:** Strictly gradient-free conversion and inference (forward-only activation capture, analytical ridge/subspace solves, algebraic compression, deterministic validation selection; zero backpropagation, PyTorch, or MLX dependencies).

---

## 1. Post-Bugfix Runtime Contract (`P4-G0a`)

Upstream `main` (`2f31cc4`) added ObjC autorelease pool draining to `src/metal/bridge.m` (`refract_metal_autorelease_pool_push/pop`), request-scoped pools in `src/serve/server.zig`, and Qwen4 QSA/KV shrink + GuestScope spill. Phase IV extends the same thread-local LIFO autorelease discipline across standalone compiler and evaluation loops (`phase3_eval.zig`, `phase3_pipeline.zig`, `wsp.zig`, `block_compile.zig`, `phase4_solver.zig`, `phase4_pipeline.zig`) without altering GPU command retirement or buffer ownership.

- Post-fix control baseline frozen in [phase4_control_manifest.json](phase4_control_manifest.json) before any Phase IV compilation.
- Lifecycle/leak regression `AWSP-P4-G0a` verifies repeated `create -> prefill -> decode -> reset -> large->small -> deinit` cycles stabilize footprint with zero leaks or stale state.
- All Phase I/II/III RFRT checkpoints and `phase3_ledger.jsonl` remain byte-immutable; Phase IV logs exclusively to [phase4_ledger.jsonl](phase4_ledger.jsonl).

---

## 2. Frozen Multi-Domain Corpus & Strict Manifest Protocol (`P4-G0`)

Implemented natively in [phase4_corpus.zig](../../../src/conversion/phase4_corpus.zig) and frozen in [phase4_corpus_manifest.json](phase4_corpus_manifest.json) (`schema_version=2`, `split_seed="refract-phase4-split-v1-20260401"`, Qwen3.8 BPE tokenizer SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`):

- **Corpus totals:** `6,760` accepted documents (`13,498,762` Qwen3.8 tokens), `18,007` Phase III FineWeb-Edu/WikiText-2 documents explicitly excluded, `72` exact/URL/MinHash near-duplicates rejected.
- **Six domains (pinned HF revisions):** `fineweb_edu` (`30%`), `dolma_prose` (`25%`, Gutenberg/S2/Wiki/C4/CC), `code` (`20%`, The Stack v2 dedup permissive SPDX blobs fetched from Software Heritage S3), `math` (`10%`, FineMath-4plus), `chat` (`10%`, OASST1 conversation trees), `multilingual` (`5%`, FineWeb-2 `deu/fra/spa/cmn/dan`).
- **Partitioning:** Deterministic SHA-256 group-key split (`calibration`, `development`, `confirmation`) preserving conversation trees and repositories intact.
- **Frozen manifest hashes:**
  - `corpus_tokens.bin`: `7dcb6909b3c19512eb766c2e0788c24bc8617bc6d30b1b8c0ef137da2586d630`
  - `fit_manifest.json`: `919c3b5c304dc2f8adfce4245452aac682c134ff4567fd8bbb1fd8190cdf40eb` (nested tiers `diverse_2048`, `diverse_8192`, `diverse_32768`, `diverse_131072`, `fw_only_32768`, `diverse_32768_longhist`, `dev_act_val_4096`)
  - `dev_manifest.json`: `9e625b89ccaf162529780b3400ac51982202b9d996ed5bd9626e0b70dc7414c7` (`1k`: 36w, `4k`: 12w, `16k`: 8w, `32k`: 8w, `128k`: 2w)
  - `confirm_manifest.json`: `3729f44179c1c618aebc0b383daa005ac05fdd64194b9d7c8b64bcdae8886de4` (`1k`: 36w, `4k`: 12w, `16k`: 8w, `32k`: 8w, `128k`: 4w)
- **Fail-closed contract:** `loadFrozenEvalSuite` verifies manifest SHA-256, `corpus_tokens.bin` SHA-256, tokenizer SHA-256, and every window's prompt/target/full SHA-256 before any forward pass. Confirmation requires `--allow-confirmation`, read-only checkpoint SHA-256 verification, and complete-suite execution (`IncompleteConfirmationSubsetForbidden` on any subset flag).

---

## 3. Memory-Bounded Streaming Analytical Compiler (`P4-G1`)

Implemented in [phase4_solver.zig](../../../src/conversion/phase4_solver.zig):

- **Exact streaming primal sufficient statistics:** For SwiGLU features $X \in \mathbb{R}^{N \times f}$ ($f = d_{\mathrm{ff}} = 17{,}408$) and residual targets $R = Y_{\mathrm{src}} - H_{\mathrm{mid}} - X W_0 \in \mathbb{R}^{N \times d}$ ($d = 5{,}120$), accumulates $G = \sum_j X_j^\top D_j X_j \in \mathbb{R}^{f \times f}$ and $C = \sum_j X_j^\top D_j R_j \in \mathbb{R}^{f \times d}$ in FP64 via `cblas_dsyrk` / `cblas_dgemm` with constant $O(f^2 + fd)$ memory regardless of $N$.
- **Per-channel validation selection:** Evaluates held-out residual energy $E_{v,c}(\delta_c) = e_{v,c} - 2\delta_c^\top C_{v,c} + \delta_c^\top G_v \delta_c$ across $\lambda = \lambda_{\mathrm{rel}} \operatorname{tr}(G)/f$ with exact prior fallback ($\lambda_c = \infty$, $\Delta w_c = 0$), solved via LAPACK `dpotrf_` / `dpotrs_`.
- **Bounded-rank supervised subspace solver:** Deterministic Rademacher range sketch of $C_{\mathrm{tr}}$ + two-pass MGS orthonormal basis $U \in \mathbb{R}^{f \times r}$ projecting the exact prior-centered ridge problem to $O(r^2 + rd)$ memory (`--p4-solver subspace_supervised --p4-subspace-rank R`).
- **Pre-allocation UMA planner & graph propagation:** `MemoryPlan.estimate` bounds total host+Metal live bytes against `--p4-mem-budget-gib` (default `90 GiB`) before allocating; `compileReducedBackboneStreaming` propagates modified $W_{\mathrm{down}}^*$ through the live candidate forward graph (`cblas_sgemm` + streaming Metal layers) so every downstream edit sees true shifted candidate activations.

---

## 4. State-Aware Recall & Hierarchical Background Attention (`P4-G3`, `P4-G4`)

Implemented in [photon_ops.metal](../../../kernels/photon_ops.metal), [photon_kernels.zig](../../../src/metal/photon_kernels.zig), [photon_runtime.zig](../../../src/metal/photon_runtime.zig), and [session.zig](../../../src/generation/session.zig):

- **Diagnostic Oracle & Fidelity Harness (`P4-G3`):**
  - Captures exact candidate post-RoPE K and V during causal forward (`oracle_exact_k`) for matched A–F isolation: Mode A (`mean_key_q` + stateless `H=16`), Mode B (`needle_oracle` + stateless `H=16`), Mode C (`fixed_trace` of Mode A + `exact_kv_oracle`), Mode D (`needle_oracle` + `exact_kv_oracle`), Mode E (`dense_exact_kv_oracle`), Mode F (Native HINT8), plus configurable halo sweep (`--p4-halo-blocks 1..8`) and per-layer K/V cosine and relative L2 error (`measureRecallKvFidelityVsExactOracle`).
- **Deployable Bounded-Memory INT8 Historical KV Store (`.compressed_kv_int8`):**
  - Quantizes completed $B=16$ candidate post-RoPE K/V blocks per head/token into INT8 (`quantize_kv_blocks_i8_f32`) with FP32 scales inside a strict byte-capped `MetalKvCache(.i8)` (`--p4-kv-cap-mib`, default `256`–`1024 MiB`), pinning sink block `0` and managing remaining slots via recency ring (`CompressedKvBlockIndex`).
  - On recall hit, dequantizes directly into `recall_kv` (`dequantize_kv_blocks_i8_to_f32`) with zero stateless GDN rematerialization and `0` lower-encoder dispatches; on evicted cache miss, falls back transparently to `stateless_halo`.
- **Disjoint 3-Level Hierarchical Background Tree (`P4-G4`):**
  - Maintains exact token-weighted merged parent summaries in `bg_summary_kv` (`L0`: $B=16$ tokens, `L1`: $16 \times 16 = 256$ tokens, `L2`: $16 \times 256 = 4{,}096$ tokens) using exact weighted mean merging ($\mu = w\mu_a + (1-w)\mu_b$).
  - `buildDisjointBgFrontier` emits an indexed frontier (`bg_frontier_ids`, `bg_log_w_buf`) covering every eligible unrefined historical token **exactly once** (zero double-counting with recalled blocks or local SWA), dispatched via `causal_sdpa_swa_recall_bg_indexed_f32`:
    - `hier_l1`: collapses fully unrefined L1 groups (256 tok/node).
    - `hier_l2`: collapses fully unrefined L2 groups (4,096 tok/node), descending to L1/L0 only around recalled or partial-tail boundaries.
    - `hier_adaptive`: keeps top-$M$ (`--p4-bg-top-m 32`) highest-scoring L0 blocks individually refined and summarizes all remaining unrefined history via disjoint L1/L2 parent nodes.

---

## 5. Frozen Phase IV Checkpoints & Promoted Operating Points

| Model Label | Artifact Path (`zig-out/models/`) | `dec[1]` / $L_{\mathrm{eff}}$ | Calibration Tier / Solver | `max_seq_len` | Size | RFRT Manifest SHA-256 |
|---|---|---:|---|---:|---:|---|
| **`p4_fulldec1_div_256k` (Promoted)** | `exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt` | **64/64 (`65.75`)** | `diverse_2048` adapters + RecGen | `262,144` | `37.10 GiB` | `aaf6e0bbddfe1a041709f25c61d6b15fa4d7ff63f766cad1c1c5faa9673c3f01` |
| `p4_dec60_div32k` (Ablation) | `exp-wsp-p4-qwen38-27b-dec60-div32k-256k-hint8pc.rfrt` | `60/64` (`61.75`) | `diverse_32768` (`L12–15`, `primal_exact`) | `262,144` | `35.68 GiB` | `1b9cc46fa724515d7ffe29b5667a7eaab5ee08538601bebbf874549ef0911f59` |
| `p4_dec56_div2k` (Ablation) | `exp-wsp-p4-qwen38-27b-dec56-div2k-256k-hint8pc.rfrt` | `56/64` (`57.75`) | `diverse_2048` (`8L`, `primal_exact`) | `262,144` | `34.27 GiB` | `20742abd70283c2cdc77209c5a409f0ea3d9928295be4dadb8bb7be488f59630` |
| **`p4_dec56_div32k` (Depth Contrast)** | `exp-wsp-p4-qwen38-27b-dec56-div32k-256k-hint8pc.rfrt` | `56/64` (`57.75`) | `diverse_32768` (`8L`, `primal_exact`) | `262,144` | `34.27 GiB` | `1753145cbdf4b7896ada9776d7b4c74bd0b1d7616aadd728edbb69a3480fc50d` |

### Frozen Operating Points (Selected on `dev` Before Opening Confirmation)
- **`P4-OP-A` (Quality-First Multi-Domain & Long-Context):** `p4_fulldec1_div_256k`, `mode=rec_gen`, `W=128`, `B=16`, `K=16`, `router=mean_key_q` (`refresh=16`, `inv_temp=4.0`, `min_layer_frac=0.35`), `bg=hier_adaptive` (`top_m=32`, `bias=0.0`), `repr=compressed_kv_int8` (`cap=1024 MiB`), `--fused-hint8`.
- **`P4-OP-B` (Long-Context Tight-Budget & Retrieval):** `p4_fulldec1_div_256k` (and `p4_dec56_div32k` contrast), `mode=rec_gen`, `K=4`, `router=mean_key_q` (`refresh=16`), `bg=hier_l2` (`bias=0.0`), `repr=compressed_kv_int8` (`cap=256/512/1024 MiB`), `--fused-hint8`.
- **Matched Native Controls:** `qwen38-27b-p3-256k-hint8.rfrt` evaluated in isolated processes with both default `kv=f32` and tuned `kv=i8` (`--p4-native-kv-i8`).

---

## 6. Verification & Reproducibility Commands

```sh
# Regression & Phase IV unit/GPU suites
zig build test -Dtest-filter=AWSP --summary all
zig build test -Dtest-filter=wsp --summary all
zig build test -Dtest-filter=HETERO --summary all
zig build test -Dtest-filter=QWEN4-6 --summary all
zig build test -Dtest-filter=QWEN4-24 --summary all

# P4-G1 Compilation (example: 256K full-dec1 and dec56 diverse 32K)
zig build convert -Doptimize=ReleaseFast -- --phase4-mode g1_compile \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-base-dir zig-out/hf-cache/refract-phase4 \
  --p4-fit-tier diverse_2048 --compile-recgen \
  --export-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt

# P4-G6 One-Shot Frozen Confirmation (example: full 36w 1k)
zig build convert -Doptimize=ReleaseFast -- --phase4-mode g2_eval \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --p4-base-dir zig-out/hf-cache/refract-phase4 \
  --p4-manifest zig-out/hf-cache/refract-phase4/manifests/confirm_manifest.json \
  --allow-confirmation --p4-expected-manifest-sha 3729f44179c1c618aebc0b383daa005ac05fdd64194b9d7c8b64bcdae8886de4 \
  --p4-suite 1k --max-context 2048 \
  --phase2-rfrt zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt \
  --sparse-recall-k 16 --router-mode mean_key_q --router-refresh 16 \
  --one-softmax-bg hier_adaptive --p4-bg-top-m 32 \
  --p4-recall-repr compressed_kv_int8 --p4-kv-cap-mib 1024 --fused-hint8
```
