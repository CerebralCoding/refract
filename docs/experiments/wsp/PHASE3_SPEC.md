# REFRACT — Analytical PHOTON Conversion, Phase III Specification

**Branch:** `exp/wsp`  
**Starting revision:** `8d89863ddc60a786d28b0fb2877dcdeea7fcc83b`  
**Date:** 2026-12-15  
**Platform:** Native Zig `0.17.1` + Metal 4 (`MacOSX27.3.sdk`, Metal Toolchain `27C47`), Apple M5 Max, `128 GiB` UMA, macOS `27.2.1`  
**Constraint:** Strictly gradient-free operator compilation & forward-only analytical calibration (zero backpropagation, AdamW, LoRA training, or student-logit distillation).

---

## 1. Frozen Experiment Contract & Disjoint Partitions (`P3-G0`)

All evaluation partitions are frozen in [phase3_manifest.json](phase3_manifest.json) (`schema_version=1`, `seed=20260301`, tokenizer SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`):

| Partition | Role | Source Files | Windows | Window Len | Scored Targets | Combined SHA-256 |
|---|---|---|---:|---:|---:|---|
| `wt2_dev_reg_1k` | Development regression only (retired Phase II `val_test`) | `wikitext2-full/val_0500..0900` | 16 | 1,088 | 16,384 | `72dae6d06cfe7544` |
| `fw_dev_1k` | Development validation (1K) | `fineweb-edu-qwen38/train_fw_00000..09900` | 32 | 1,088 | 32,768 | `dd84c34fc5b7792b` |
| `fw_dev_4k` | Development validation (4K) | `fineweb-edu-qwen38/train_fw_00000..09900` | 8 | 4,096 | 8,192 | `e7f892c223244224` |
| `fw_confirm_1k` | **Untouched final confirmation (1K)** | `fineweb-edu-qwen38/train_fw_12000..14900` | 32 | 1,088 | 32,768 | `159a6c7cd0aff61e` |
| `fw_confirm_4k` | **Untouched final confirmation (4K)** | `fineweb-edu-qwen38/train_fw_12000..14900` | 8 | 4,096 | 8,192 | `0d49e7a3665f7d3a` |

- `fw_confirm` is structurally gated behind explicit `--allow-confirmation` (`error.ConfirmationPartitionBlocked` otherwise) and has 0 file overlap and 0 slice-hash overlap with `fw_dev`.
- `--use-test-split` in [phase2_pipeline.zig](../../../src/conversion/phase2_pipeline.zig) is guarded to reject compilation/calibration/RecGen selection on test splits (`error.TestSplitLeakageBlocked`).
- Paired NLL/PPL evaluation asserts identical target-sequence SHA-256 across Native HINT8 and PHOTON candidates, using FP64 log-sum-exp and deterministic 1,000-resample paired window bootstrap (`seed=20260301`) for 95% confidence intervals.

---

## 2. Immutable Model Artifacts & Frozen Operating Points

All baseline and candidate checkpoints remain byte-immutable on disk:

| Model Label | Artifact Path | Fine Layers (`dec[1]`) | $L_{\mathrm{eq}}$ | Params | `max_seq_len` | RFRT SHA-256 |
|---|---|---:|---:|---:|---:|---|
| `native_hint8` (Official) | `zig-out/models/qwen38-27b-official-hint8.rfrt` | 64 | 64.00 | 27.7B | 262,144 | `7189a13d7b96595d6828671e830bd9f2203ac1f8bf37438b5db17d77e5e052be` |
| **`native_p3_256k` (New)** | `zig-out/models/qwen38-27b-p3-256k-hint8.rfrt` | **64** | **64.00** | **27.7B** | **262,144** | `3f8a849bd53392d0027a2f116ff6b3b037776a3139fe06118c1879fba47a5551` |
| `full_dec1` (Phase I) | `zig-out/models/exp-wsp-qwen38-27b-c44-fulldec1-nobos-recgen-hint8pc.rfrt` | 64/64 | 65.75 | 35.035B | 4,096 | `f307b1dd3a6b186cd4b54bc5c4fb992328219b16737f2cee6a55f093d0aaf5b7` |
| `dec60` (Phase II) | `zig-out/models/exp-wsp-p2-qwen38-27b-dec60-macroblock-hint8pc.rfrt` | 60/64 | 61.75 | 33.513B | 4,096 | `942ddf909bb306f974aaa6b9ed89dee7091cae40b1255e2ffb1af2cf846408af` |
| `dec56` (Phase II) | `zig-out/models/exp-wsp-p2-qwen38-27b-dec56-compiled-hint8pc.rfrt` | 56/64 | 57.75 | 31.991B | 4,096 | `c3054dc0b13440524d84a290472dbdae0c9fdacdff0a9ef1246dee2dd265b9ce` |
| **`dec56_256k` (New, Promoted)** | `zig-out/models/exp-wsp-p3-qwen38-27b-dec56-256k-hint8pc.rfrt` | **56/64** | **57.75** | **31.991B** | **262,144** | `6aa9b0a81514f7fde8946c837c19f3f5e35bc0d81daa3d99d6fb171e456df076` |
| `q35_0.8b_dec23` (Phase II) | `zig-out/models/exp-wsp-p2-qwen35-0.8b-dec23-compiled-hint8pc.rfrt` | 23/24 | 24.25 | 1.297B | 4,096 | `7f0b7337f8d23fa9502202007664f378b23b4c9a68dc5e0b5a469c0a6b3f4fea` |
| **`q35_0.8b_dec23_256k` (New)** | `zig-out/models/exp-wsp-p3-qwen35-0.8b-dec23-256k-hint8pc.rfrt` | **23/24** | **24.25** | **1.297B** | **262,144** | `2fe0df3fd816c83361c1dc624de0c66fb284145ee156951efe95374df77504e6` |

### Frozen Operating Points for Confirmation (`P3-G7` / `P3-G8`)

- **OP-1 (`dec56_p3_k16` — High-Throughput `O(1)` SWA+Recall):** `mode=rec_gen`, `W=128`, `B=16`, `K=16`, `bg=none`, `--fused-hint8` (pre-rotated W8A32 decode + deferred `M = r_1 + 1` prefix batching + UMA zero-copy + compact KV), `router=lightning_indexer`. Evaluated at `1K`, `16K`, `32K`, and `128K`.
- **OP-2 (`dec56_p3_k4_retrieval` — Tight-Budget Causal Retrieval & General Capabilities):** `mode=rec_gen`, `W=128`, `B=16`, `K=4`, `bg=none`, `--fused-hint8`, `router=mean_key_q` (`min_frac=0.35`, `inv_temp=4.0`, `refresh=16`, non-sink head weighting $(1-p_0)^2 p^2$, causal forward-continuation $\gamma=0.85$, causal early-probe `tail=8`). Evaluated on `1K` prose, `1K` & `16K` unseen needles, and 42-task capabilities.
- **OP-3 (`dec56_p3_long_k4_bg` — Extended-Context Tight Budget with Coarse Background):** `mode=rec_gen`, `W=128`, `B=16`, `K=4`, `bg=mean` (`bias=0.0`), `--fused-hint8`, `router=mean_key_q` (`min_frac=0.35`, `inv_temp=4.0`, `refresh=16`). Evaluated at `4K`, `16K`, `32K`, and `128K`.
- **Extended-Context Resolution (`16K`, `32K`, `128K`):** Fixed the artificial `max_seq_len = 4096` export bug in [phase2_pipeline.zig](../../../src/conversion/phase2_pipeline.zig) (`exportHint8PcStreaming` now writes `t_cfg.max_position_embeddings = 262144` from source HF config), decoupled checkpoint capacity from session allocation in [photon_runtime.zig](../../../src/metal/photon_runtime.zig) and [gdn_metal.zig](../../../src/qwen38/gdn_metal.zig), and implemented exact tiled SWA prefill so `16K`, `32K`, and `128K` run end-to-end with zero silent truncation. Legacy `max_seq_len=4096` and `max_seq_len=0` checkpoints remain 100% backward compatible.

---

## 3. Phase III Mechanisms (Opt-In, Zero-Gradient)

### 3.1 Query-Aware Causal Candidate-Space Routing (`P3-G1`, `P3-G2`)
Implemented in [photon_ops.metal](../../../kernels/photon_ops.metal), [photon_kernels.zig](../../../src/metal/photon_kernels.zig), and [photon_runtime.zig](../../../src/metal/photon_runtime.zig):
1. **Strict Causal Eligibility:** Block $m$ covering $[mB, (m+1)B)$ is eligible at token $t$ iff $(m+1)B \le \max(0, t - W)$ (`eligibleRecallBlockCount`), strictly disjoint from local SWA $[t-W, t]$.
2. **Candidate-Space Block Scoring:** At every retained full-attention layer $\ell \ge \lfloor 0.35 L_{\mathrm{dec1}} \rfloor$, live post-RoPE query $q_t^{\ell,h}$ scores completed post-RoPE block key means $\mu_{k,m}^{\ell,kv(h)}$ (stored in compact `bg_summary_kv`, 0 extra training parameters):
   $$s_{t,m}^{\ell,h} = \frac{(q_t^{\ell,h})^\top \mu_{k,m}^{\ell,kv(h)}}{\sqrt{d_h}}, \qquad p_{t,m}^{\ell,h} = \operatorname{softmax}_m\!\left(\tau \cdot s_{t,m}^{\ell,h}\right), \quad \tau = \sqrt{B} = 4.0.$$
   Scaling by $\tau = \sqrt{B}$ analytically compensates for the $1/\sqrt{B_{\mathrm{eff}}}$ variance shrinkage of block-mean keys relative to single-token keys.
3. **Non-Sink Head Concentration Weighting:** Query-independent attention-sink heads collapsing onto block 0 ($p_{t,0}^{\ell,h} \to 1$) are analytically suppressed without hardcoding block-0 masks:
   $$S_t[m] = \sum_{\ell \ge \ell_{\min}} \frac{1}{H} \sum_{h=1}^{H} \left(1 - p_{t,0}^{\ell,h}\right)^2 \left(p_{t,m}^{\ell,h}\right)^2.$$
4. **Causal Forward-Continuation Propagation:** Strictly within eligible completed blocks $0 \le m < E(t)$, $S_t^{\mathrm{eff}}[m] = S_t[m] + \gamma S_t[m-1]$ ($\gamma = 0.85$) captures key-tag $\to$ value continuations crossing $B=16$ boundaries within the exact fixed budget $K$.
5. **Strictly Causal Early-Probe Prefill (`tail = 8`):** For prompts longer than $W+32$, `prefillCore` runs $[0, T_p - 8)$, probes at $T_p - 9$ (strictly after user query completion in ChatML), materializes $K$ blocks from $E(T_p - 9)$, and steps the final 8 suffix tokens through `stepForcedToken` so assistant/template tokens attend to recalled context and populate GDN + SWA state causally.
6. **Diagnostic Oracles:** `needle_oracle`, `candidate_exact_mass_oracle`, `recent_eligible`, `random_eligible`, `quest_minmax`, `quest_hybrid` are all implemented and tested (`AWSP-P3-G1`, `AWSP-P3-G1b`).

### 3.2 Metal Runtime & Memory Architecture (`P3-G4`)
1. **Quantization Fidelity Formula:** Both Native Qwen3.8 HINT8 and PHOTON HINT8-PC store signed 256-pt FWHT-rotated INT8 rows $w^{(8)}_{ji} \in [-127, 127]$ with per-channel FP32 scale $s_{w,j}$. During decode (`--fused-hint8`), both execute W8A32 pre-rotated dot products:
   $$\hat{y}_{tj} = s_{w,j} \sum_{i=1}^{d} \bigl(\operatorname{FWHT}_{256}(x_t)\bigr)_i \, w^{(8)}_{ji} + b_j,$$
   eliminating repeated inline FWHT rotations, fusing RMSNorm+FWHT, fusing SwiGLU gate/up, and fusing residual adds (`AWSP-P3-G4b` parity `< 1e-5` relative error; 0.8B `K=0` PPL `15.1640` vs `15.1644`).
2. **Exact Deferred `M = r_1 + 1` Prefix+Token Batching:** At every $C_1 = 4$ chunk boundary during RecGen decode, `encodeCascadeTopDownFrom` defers `dec[0]`'s $r_1$-row coarse prefix pass (`conv_out`) and fuses it with the first token of the next chunk (`M = r_1 + 1 = 3` rows) via `gemv_hint8_pc_prerotated_*_small_m_f32`. Every `dec[0]` weight matrix is read **once** across both prefix and token rows (prefix rows run stateless GDN and populate `dec_kv[0]`; token row runs stateful `swa_gdn` and attends to `dec_kv[0]` + `recall_kv` + `swa_kv`), cutting chunk-boundary latency from `108.27 ms` to `49.75 ms` with zero approximation.
3. **Compact Full-Attention KV Cache (`MetalKvCache.initCompact`):** Allocates `swa_kv`, `recall_kv`, `bg_summary_kv`, and `bg_k_minmax` exclusively for non-GDN full-attention layers (`14/56` slots on `dec56`, **4.0× cache reduction**, tested in `AWSP-P3-G4`).
4. **UMA Zero-Copy Streaming Load:** `loadPhotonWeights` uses read-only POSIX `mmap` + `CheckpointReader.openBorrowed` + immediate `munmap`, and `uploadFromCheckpointReader` frees `lower_staging` before `core_staging` with `.shared` UMA zero-copy ownership, eliminating the `36.8 GiB` host copy and `2×` `34 GiB` staging+private GPU peak (`69.2 GiB -> 34.75 GiB` on `dec56`).
5. **Host Physical Footprint Instrumentation:** Added `Device.hostPhysFootprintBytes()` and `Device.hostResidentBytes()` via Mach `task_vm_info` in [bridge.m](../../../src/metal/bridge.m) alongside Metal tracked and `[MTLDevice currentAllocatedSize]`.

### 3.3 Decoupled 128K/256K Context Architecture & Tiled SWA Prefill (`AWSP-P3-128K`)
1. **Checkpoint Export Fix:** [phase2_pipeline.zig](../../../src/conversion/phase2_pipeline.zig) (`exportHint8PcStreaming`) now serializes `max_seq_len = t_cfg.max_position_embeddings` (`262144` for Qwen3.8-27B and Qwen3.5-0.8B, matching native `rope_theta = 10,000,000`, `partial_rotary_factor = 0.25`, `rope_type = "default"`) instead of the CLI default `opts.max_context = 4096`.
2. **Strict Capacity Decoupling & Validation:**
   - [photon_weights.zig](../../../src/metal/photon_weights.zig) reads `checkpoint_max_seq_len` from RFRT Section B.
   - [photon_runtime.zig](../../../src/metal/photon_runtime.zig) (`MetalSession.initWithKvPrecision`) and [gdn_metal.zig](../../../src/qwen38/gdn_metal.zig) (`Qwen38MetalSession.init`) enforce `max_context_tokens <= checkpoint_max_seq_len` when nonzero (returning `error.ContextLengthExceeded` rather than truncating), while allocating session KV/summary/index caches strictly for the requested `max_context_tokens` (backward compatible with legacy `4096` and `0` checkpoints).
3. **Exact Tiled `dec[0]` SWA Prefill with Ring Halo:**
   - In `prefillCore` and `stepPrefillChunk`, `dec[0]` SWA prefill tiles over `SWA_PREFILL_TILE_TOKENS = 2048` tokens (aligned to `meta_size = 16`), flushing one Metal CommandBuffer per tile (and every 512 coarse `dec[1]` chunks / 512 recall-materialization blocks) to avoid macOS GPU watchdog timeouts and bound `prefill_arena` at `128K` from `> 34 GiB` OOM down to `~3.5 GiB` temporary scratch.
   - On tiles $k \ge 1$, the new `kv_ring_unpack_halo_f32` kernel in [photon_ops.metal](../../../kernels/photon_ops.metal) unpacks the exact `W = 128` prior post-RoPE K/V rows from `swa_kv` into contiguous rows `[0..W-1]`, while current-tile post-RoPE K/V write into `[W..W+tile_len-1]`. Updated `causal_sdpa_swa_f32` and `causal_sdpa_swa_recall_prefill_f32` index `pref_chunk_row = (q_idx / chunk_size) * prefix_len` and `linear_base = tile_tok_off - halo_len`, preserving exact equivalence across tile boundaries (`AWSP-P3-128K` verified `< 1e-3` max abs error across the 2048 boundary on heterogeneous GDN + full-attention stacks with `r_counts[0] = 1` and 8 continuing decode steps).

---

## 4. Acceptance Gates (Frozen Prior to Confirmation)

| Gate | Criterion |
|---|---|
| `P3-G0` | Disjoint frozen manifest (`fw_dev` / `fw_confirm` 0 overlap), matched target hashes, paired 95% CI, Phase II headline reproduced. |
| `P3-G1` | 10-control oracle diagnosis isolates routing vs materialization vs decoder on 0.8B and 27B. |
| `P3-G2` | Causal router at `K=4, elig>=28`: `>=90%` required-block recall, `>=80%` answer accuracy on native-solvable dev needles, improved 4K/16K/32K/128K prose NLL vs legacy at matched `K`. |
| `P3-G3` | Calibrated `bg=mean` evaluated at matched `K`; retained where Pareto-improving (`4K/16K/32K/128K K=4`), `bg=none` retained at `1K K=16` and `O(1)` throughput operating points. |
| `P3-G4` | `dec56` decode `>=` Native HINT8 (`18.52 tok/s`) on common 1K operating point, `>= 1.2x` stretch at 16K/32K; driver memory gap resolved (`trk == drv`); exact physical footprint and memory-vs-context slope reported across `1K..128K`. |
| `P3-G5` | Closed-loop RecGen across horizons (`H=256, 1024, 2048` at 1K, plus `16K` and `32K`): `lower_enc_disp == 0`, no progressive drift, no NaN/Inf. |
| `P3-G6` | Deeper `52/64` and `48/64` compiled with matched `raw_deletion`; promote only if `<= +5%` PPL and faster/smaller than `dec56`. |
| `P3-G7` / `P3-G8` | Untouched confirmation on `fw_confirm` across `1K`, `4K`, `16K`, `32K`, and `128K` (`<= +5%` PPL vs matched native, paired 95% CI, unseen `1K` and `16K` needles, 42-task capability suite within 5pp per category, honest Pareto frontier). |
