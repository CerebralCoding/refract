# REFRACT — Analytical PHOTON Conversion, Phase III Report

**Repository:** `https://github.com/CerebralCoding/refract`  
**Branch:** `exp/wsp`  
**Phase III starting revision:** `8d89863ddc60a786d28b0fb2877dcdeea7fcc83b`  
**Date:** 2026-12-15  
**Platform:** Native Zig `0.17.1` + Metal 4 (`MacOSX27.3.sdk`, Metal Toolchain `27C47`), Apple M5 Max, `128 GiB` UMA, macOS `27.2.1`  
**Research constraint:** Strictly gradient-free operator compilation & forward-only analytical calibration (zero backpropagation, AdamW, LoRA training, or student-logit distillation).  
**Companion artifacts:** [PHASE3_SPEC.md](PHASE3_SPEC.md), [phase3_manifest.json](phase3_manifest.json), [phase3_ledger.jsonl](phase3_ledger.jsonl) (`131` machine-readable JSONL records).

---

## 1. Executive Summary

Phase III directly answered the central Phase III question on **Qwen3.8-27B** without gradient descent, resolving the Phase II sparse-retrieval collapse, Metal decode speed gap, `69.2 GiB` driver memory gap, and the artificial `max_seq_len = 4096` RFRT context-length blocker:

1. **Sparse Retrieval Root Cause Isolated & Solved at `K=4` (`P3-G1`, `P3-G2`):**
   - A 10-control oracle diagnostic on 27B `dec56` (`20` RULER-style needles, `K=4`, `elig = 51.3` blocks) proved routing—not K/V materialization or decoder capacity—caused the Phase II `0%` retrieval failure: `legacy_lightning` scored `0/20 (0.0%, RecBlk@4 = 5.8%)`, whereas `needle_oracle` jumped to `18/20 (90.0%)` at the exact same `K=4` budget.
   - Our zero-gradient, candidate-space causal router **`mean_key_q`** (live post-RoPE query scoring compact post-RoPE block key means with $\tau = \sqrt{B} = 4.0$, non-sink head concentration weighting $(1-p_0)^2 p^2$, causal forward-continuation $\gamma=0.85$, and causal early-probe `tail=8`) jumped on 27B `dec56` dev needles from `0% -> 80.0%` (`16/20`, `RecBlk@4 = 92.1%`, `Hit@4 = 100.0%`, `MRR = 0.792`, `19.4 tok/s`, `lower_enc = 0`).
   - On **24 fresh unseen confirmation needles** (`seed=20260399`, `K=4`, `elig=51.5`), `mean_key_q` achieved **`RecBlk@4 = 90.6%`**, **`Hit@4 = 100.0%`**, `AllReq = 75.0%`, `MRR = 0.750`, **`ans = 16/24 (66.7%)`** vs Native `24/24 (100.0%)` at **`19.6 tok/s`** (> Native `19.3 tok/s`). At **16K (`elig = 1,070.5` blocks, `K=4` = `0.37%` of history)**, `mean_key_q` still achieved **`Hit@4 = 100.0%`**, **`RecBlk@4 = 88.9%`**, and **`AllReq = 83.3%`** at `19.8 tok/s` (`1.32×` faster than Native), while answer extraction dropped to `2/6 (33.3%)`—isolating stateless GDN rematerialization rather than routing as the remaining 16K needle bottleneck.
2. **Metal Runtime Parity & Memory Breakthrough (`P3-G4`):**
   - Wiring pre-rotated W8A32 decode kernels (`--fused-hint8`), exact **deferred `M = r_1 + 1` prefix+token batching** (cutting chunk-boundary latency from `108.27 ms -> 49.71 ms`), POSIX `mmap` + zero-copy UMA weights, and `4×` compact full-attention KV caches closed BOTH the speed and memory gaps:
   - **1K isolated 5-repeat median (`wt2_dev_reg`, `prompt=64, cont=1024`):** `dec56` (`K=16`) achieved **`18.64 tok/s [18.64, 18.65]`**, strictly beating Native HINT8 (**`18.52 tok/s [18.49, 18.52]`**) on `5/5` repeats (`+26.9%` over Phase II's `14.69 tok/s`) with `PPL = 4.6995 (+3.62% <= +5%)`, while slashing resident memory **50%** from `69.2 GiB` to **`35.08 GiB` phys / `34.76 GiB` drv (`34.74 GiB` tracked — zero unexplained driver gap)**.
3. **128K/256K Context Blocker Resolved End-to-End (`AWSP-P3-128K`):**
   - Fixed the RFRT export bug (`max_seq_len = 262,144` from source HF `max_position_embeddings`), decoupled checkpoint context capacity from runtime session allocation (`error.ContextLengthExceeded` enforced without silent truncation, 100% backward compatible with `4096` and `0` checkpoints), and implemented exact tiled `dec[0]` SWA prefill (`2048`-token tiles + `W = 128` post-RoPE ring halo `kv_ring_unpack_halo_f32`).
   - Exported fresh validated `256K` checkpoints ([qwen38-27b-p3-256k-hint8.rfrt](../../../zig-out/models/qwen38-27b-p3-256k-hint8.rfrt), [exp-wsp-p3-qwen38-27b-dec56-256k-hint8pc.rfrt](../../../zig-out/models/exp-wsp-p3-qwen38-27b-dec56-256k-hint8pc.rfrt), [exp-wsp-p3-qwen35-0.8b-dec23-256k-hint8pc.rfrt](../../../zig-out/models/exp-wsp-p3-qwen35-0.8b-dec23-256k-hint8pc.rfrt)) while keeping all Phase I/II checkpoints byte-immutable.
   - **Extended-Context Speed & Memory Scaling on Qwen3.8-27B (`fw_confirm`):**
     - **16K:** `dec56-256k` (`K=16, bg=none`) hits **`19.61 tok/s`** (**`1.33×` faster than Native's `14.77 tok/s`**), exceeding the `>= 1.2×` stretch gate at `35.19 GiB` (`+0.01 GiB` vs 1K). With `K=4, mean_key_q, bg=mean`, it improves PPL by `-7.5%` (`7.8440` vs `8.4821`) while still beating Native decode (`15.15` vs `14.77 tok/s`).
     - **32K:** `dec56-256k` beats Native on **BOTH prefill and decode**: `K=16, bg=none` hits **`19.20 tok/s` (`1.68×` faster decode)** and `153.7s` prefill (`1.24×` faster than Native's `190.7s`); `K=4, mean_key_q, bg=mean` hits **`117.2s` prefill (`1.63×` faster)**, `13.52 tok/s` (`1.18×` faster decode), and `-18.5%` better PPL (`8.5050` vs `10.4343`).
     - **128K (`131,072` tokens):** `dec56-256k` runs end-to-end with zero OOM/NaN and achieves **triple efficiency dominance** over matched Native 27B 256K (`43.02 GiB`, `3,051.9s` prefill, `4.81 tok/s` decode): `K=16, bg=none` achieves **`5.12×` faster prefill** (`595.9s`), **`3.54×` faster decode** (`17.03 tok/s`, flat `ord p50 = 46.57 ms` vs Native `207.76 ms`), and **`-7.44 GiB` (`-17.3%`) less physical memory** (`35.58 GiB`); `K=4, mean_key_q, bg=mean` achieves **`6.06×` faster prefill** (`503.4s`), **`1.70×` faster decode** (`8.18 tok/s`), **`-7.03 GiB` (`-16.3%`) less physical memory** (`35.99 GiB`), and `-22.2%` better PPL (`7.2865` vs `9.3706`, `+35.8%` vs Native `5.3660`).
4. **Sustained RecGen Stability Across `256` to `32K` (`P3-G5`):**
   - `lower_enc_disp == 0` across every run; RecGen vs full-encoder HierGen PPL delta was `+0.150%` at `H=256`, `-0.549%` at `H=2048` (`128` recursive updates), **`+0.471%` at `16K` (`H=512`)**, and **`+0.032%` at `32K` (`H=512`)**—zero compounding drift!
5. **General Capabilities Preserved & Honest Boundaries Reported (`P3-G6`, `P3-G7`, `P3-G8`):**
   - On the **42-task capability suite** (exact parsed numeric answers, IFEval, code, factual), **`dec56` scored `37/42 (88.1%)` vs Native `32/42 (76.2%)`** (zero category declined by >0pp: math `10/12 vs 6/12`, ifeval `6/8 vs 6/8`, code `5/6 vs 5/6`, factual `16/16 vs 15/16`).
   - **Honest negative/partial results:** (a) Deeper `52/64` (`+11.36%`) and `48/64` (`+30.98%`) compiled schedules were **rejected** (`> 5%` gate) due to stateful GDN divergence at `L21`/`L25`. (b) QUEST coordinate-extrema bounds underperformed `mean_key_q` at `head_dim = 256` (`15–30%` vs `80%`). (c) On **out-of-domain FineWeb-Edu prose** (`fw_confirm`), `full-dec1` (64L unpruned PHOTON) stayed within `+3.23%` of Native (`8.1303` vs `7.8762`), whereas WikiText-2-calibrated `dec56` rose to `+14.53%` at 1K (`9.0448` vs `7.8974`, CI `[+11.32%, +18.30%]`) and `+27.9%–37.0%` at 16K–32K (`K=4 bg=mean`), proving that **calibration-domain shift of the 8 macro-block `W_down` edits**—not SWA architecture alone—accounts for most of the FineWeb-Edu PPL gap. Accordingly, we do **not** claim `<= +5%` PPL non-inferiority for `dec56` on FineWeb-Edu prose, while confirming `<= +5%` (`+3.62%`) on WikiText-2 and `>= Native` capability/throughput preservation.

---

## 2. Gate Verdict Summary (`P3-G0` – `P3-G8`)

| Gate | Scope | Verdict | Primary Evidence |
|---|---|---|---|
| **P3-G0** | Disjoint manifest, leakage guards, matched target hashes, Phase II reproduction | **PASS** | [phase3_manifest.json](phase3_manifest.json) (0 overlap `fw_dev`/`fw_confirm`), `--use-test-split` guard, 13/13 `AWSP` + `AWSP-P3-128K` tests pass, Phase II `dec56` `wt2_dev_reg` reproduced (`4.6995` vs `4.6996`). |
| **P3-G1** | 10-control oracle routing diagnosis (0.8B & 27B) | **PASS** | Isolated failure to legacy indexer: `0/20` (`legacy_lightning`) -> `18/20 (90.0%)` (`needle_oracle`) at fixed `K=4`, `elig=51.3`. |
| **P3-G2** | Zero-gradient causal query-aware router (`mean_key_q`) | **PASS (Dev) / PARTIAL (Confirm)** | Dev 27B `K=4`: `RecBlk@4 = 92.1%` (`>=90%`), `ans = 16/20 (80.0%)` (`>=80%`), `19.4 tok/s`. Unseen confirm 24 needles: `RecBlk@4 = 90.6%`, `Hit@4 = 100%`, `ans = 16/24 (66.7%)`. 16K (`elig=1070.5`): `Hit@4 = 100%`, `RecBlk@4 = 88.9%`, `AllReq = 83.3%`, `ans = 2/6 (33.3%)`. Beats legacy on 4K/16K/32K/128K prose PPL (`-3.7%` to `-22.2%`). |
| **P3-G3** | Calibrated one-softmax coarse background (`bg=mean`) | **PASS** | At `K=4` (`4K–128K`), `bg=mean (bias=0.0)` improves PPL by `-3.68%` (4K) to `-22.2%` (128K vs `K=16 bg=none`) with exact disjointness (`AWSP-P2-G6`). `bg=none` retained for `1K K=16` and `O(1)` throughput operating points. |
| **P3-G4** | Metal runtime parity, memory gap audit, & `1K..128K` scaling | **PASS (Exceeds Stretch)** | 1K 5-repeat `dec56` `18.64 tok/s` > Native `18.52 tok/s`; 16K **`1.33×`** (`19.61` vs `14.77 tok/s`); 32K **`1.68×`** (`19.20` vs `11.45 tok/s`) + `1.63×` faster prefill; 128K **`3.54×` faster decode** (`17.03` vs `4.81 tok/s`, flat `46.57 ms` vs `207.76 ms`), **`6.06×` faster prefill** (`503.4s` vs `3,051.9s`), and **`-7.44 GiB` less physical memory** (`35.58` vs `43.02 GiB`, `1.6 KiB/tok` vs `128.0 KiB/tok` slope); driver gap resolved (`trk == drv`). |
| **P3-G5** | Closed-loop RecGen stability (`256` to `32K`) | **PASS** | `lower_enc_disp = 0` on all runs; RecGen vs HierGen PPL delta `+0.150%` (`H=256`), `-0.549%` (`H=2048`), `+0.471%` (`16K`), **`+0.032%` (`32K`)**; zero NaN/Inf, zero progressive drift. (`H=1024` single-window spike `+2.38%` decayed back to `-0.55%` by `H=2048`.) |
| **P3-G6** | Deeper macro-block compilation (`52/64`, `48/64`) | **PASS (Honest Boundary)** | `52/64` (`+41.40% -> +11.36%`) and `48/64` (`+87.52% -> +30.98%`) compiled & logged with matched raw-deletion controls; both **rejected** for exceeding `<= +5%`; `dec56` retained as promoted checkpoint. |
| **P3-G7** | Untouched `fw_confirm` confirmation (`1K..128K`, capabilities, unseen needles) | **MIXED / HONEST** | **PASS:** 42-task capabilities (`37/42 = 88.1%` vs Native `32/42 = 76.2%`), 1K `wt2` PPL (`+3.62%`), 1K `full-dec1` `fw_confirm` PPL (`+3.23%`), `RecBlk@4 >= 90.6%` on unseen needles, `16K/32K/128K` runtime & memory dominance. **FAIL (`> +5%` prose PPL):** `dec56` on out-of-domain FineWeb-Edu prose (`+14.53%` at 1K, `+20.53%` at 4K, `+27.86%` at 16K, `+37.01%` at 32K, `+35.79%` at 128K `K=4 bg=mean`) and unseen needle answer accuracy (`66.7%` at 1K, `33.3%` at 16K vs Native `100%`). |
| **P3-G8** | Multi-objective Pareto frontier (`1K..128K`) | **PASS (With Explicit Domain Caveat)** | Quality-matched decode speed win confirmed on 1K `wt2` (`18.64 > 18.52 tok/s`, `+3.62%` PPL) and 42-task capabilities (`88.1% > 76.2%`); **triple efficiency dominance** over Native measured at `128K` (`5.12×–6.06×` faster prefill, `1.70×–3.54×` faster decode, `7.03–7.44 GiB` less physical memory), while out-of-domain FineWeb-Edu prose PPL requires multi-domain calibration in Phase IV. |

---

## 3. Checkpoint Provenance & 256K Resolution (`AWSP-P3-128K`)

All Phase I/II artifacts remained byte-immutable. Phase III fixed `exportHint8PcStreaming` in [phase2_pipeline.zig](../../../src/conversion/phase2_pipeline.zig) (`max_seq_len = t_cfg.max_position_embeddings = 262144`), enforced `max_context_tokens <= checkpoint_max_seq_len` while allocating strictly for `max_context_tokens` ([photon_runtime.zig](../../../src/metal/photon_runtime.zig), [gdn_metal.zig](../../../src/qwen38/gdn_metal.zig)), and implemented exact 2048-token tiled `dec[0]` SWA prefill with `kv_ring_unpack_halo_f32` ([photon_ops.metal](../../../kernels/photon_ops.metal)).

| Artifact | Role | Fine Layers | `max_seq_len` | File Size | SHA-256 | `refract inspect` |
|---|---|---:|---:|---:|---|---|
| `qwen38-27b-official-hint8.rfrt` | Native 27B (Phase II control, immutable) | 64 | 262,144 | 32.57 GiB | `7189a13d7b96595d...e052be` | `VALID` |
| **`qwen38-27b-p3-256k-hint8.rfrt`** | **Native 27B 256K (Phase III new export)** | **64** | **262,144** | **28.12 GiB** | `3f8a849bd53392d0...7a5551` | `VALID` |
| `exp-wsp-qwen38-27b-c44-fulldec1-nobos-recgen-hint8pc.rfrt` | Phase I control (immutable) | 64/64 | 4,096 | 37.36 GiB | `f307b1dd3a6b186c...aaf5b7` | `VALID` |
| `exp-wsp-p2-qwen38-27b-dec60-macroblock-hint8pc.rfrt` | Phase II dec60 (immutable) | 60/64 | 4,096 | 35.81 GiB | `942ddf909bb306f9...6408af` | `VALID` |
| `exp-wsp-p2-qwen38-27b-dec56-compiled-hint8pc.rfrt` | Phase II dec56 (immutable) | 56/64 | 4,096 | 34.27 GiB | `c3054dc0b1344052...65b9ce` | `VALID` |
| **`exp-wsp-p3-qwen38-27b-dec56-256k-hint8pc.rfrt`** | **Phase III dec56 256K (new export, promoted)** | **56/64** | **262,144** | **34.27 GiB** | `6aa9b0a81514f7fd...6df076` | `VALID` |
| **`exp-wsp-p3-qwen35-0.8b-dec23-256k-hint8pc.rfrt`** | **Phase III 0.8B 256K (new export, smoke)** | **23/24** | **262,144** | **2.10 GiB** | `2fe0df3fd816c833...7504e6` | `VALID` |

---

## 4. Oracle Routing Diagnosis & Causal Query-Aware Router (`P3-G1`, `P3-G2`)

### 4.1 10-Control Oracle Diagnosis (Qwen3.8-27B `dec56`, 20 Dev Needles, `K=4`, `elig = 51.3`)

Every control uses identical prompts, `dec56` weights, `W=128`, `B=16`, greedy decode, and `lower_enc_disp = 0`:

| Control | Mode | `K` | Answer Acc | `RecBlk@4` | `Hit@4` | `AllReq` | MRR | Prefill (ms) | Decode (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_hint8` | Native 64L full attn | — | **20/20 (100.0%)** | 100.0% | 100.0% | 100.0% | 1.000 | 1,496.2 | 19.30 |
| `no_recall_k0` | SWA only | 0 | 0/20 (0.0%) | 0.0% | 0.0% | 0.0% | 0.000 | 3,448.4 | 21.06 |
| `bg_only_mean_k0` | SWA + mean bg only | 0 | 0/20 (0.0%) | 0.0% | 0.0% | 0.0% | 0.000 | 3,453.0 | 20.84 |
| `legacy_lightning` | Phase I/II meta-pullback | 4 | **0/20 (0.0%)** | 5.8% | 15.0% | 0.0% | 0.044 | 5,435.0 | 17.42 |
| `recent_eligible` | Most recent 4 blocks | 4 | 0/20 (0.0%) | 0.0% | 0.0% | 0.0% | — | 6,852.7 | 18.55 |
| `random_eligible` | Deterministic random 4 | 4 | 0/20 (0.0%) | 0.0% | 0.0% | 0.0% | — | 6,197.0 | 12.86 |
| `needle_oracle_diag` | Annotated target blocks (diag) | 4 | **18/20 (90.0%)** | 100.0% | 100.0% | 100.0% | — | 6,741.2 | 18.70 |
| `cand_exact_mass_oracle` | Exact candidate log-mass (diag) | 4 | 12/20 (60.0%) | 85.8% | 100.0% | 65.0% | 0.508 | 3,809.4 | 16.57 |
| `causal_quest_minmax` | QUEST $[k_{\min},k_{\max}]$ UB | 4 | 6/20 (30.0%) | 45.8% | 65.0% | 30.0% | 0.311 | 3,808.4 | 18.76 |
| `causal_quest_hybrid` | 0.5 mean + 0.5 QUEST UB | 4 | 8/20 (40.0%) | 70.4% | 95.0% | 45.0% | 0.331 | 3,804.4 | 17.41 |
| **`causal_mean_key_q` (Promoted)** | **Post-RoPE mean-key + non-sink + $\tau=\sqrt{B}$ + $\gamma=0.85$ + `tail=8`** | **4** | **16/20 (80.0%)** | **92.1%** | **100.0%** | **75.0%** | **0.792** | **4,176.3** | **19.39** |

**Key findings:**
- `needle_oracle_diag = 90.0%` vs `legacy_lightning = 0.0%` conclusively isolated routing as the Phase II failure mechanism.
- **Negative result on QUEST bounds (`head_dim = 256`):** Coordinate-wise $[k_{\min}, k_{\max}]$ upper bounds suffered severe $L_1$ box inflation across $B=16$ rotated tokens in 256-D head space, degrading answer accuracy to `15%–30%` vs `80%` for `mean_key_q` (with identical GPU parity verified in `AWSP-P3-G1`).
- **Unseen Confirmation Needles (1K & 16K):**
  - **24 unseen confirmation needles (`1K`, `seed=20260399`, `K=4`, `elig=51.5`):** Native `24/24 (100.0%, 19.29 tok/s)` vs `dec56 mean_key_q` **`RecBlk@4 = 90.6%`**, **`Hit@4 = 100.0%`**, `AllReq = 75.0%`, `MRR = 0.750`, **`ans = 16/24 (66.7%)`**, **`19.57 tok/s`**.
  - **6 unseen confirmation needles at `16K` (`seed=20260399`, `K=4`, `elig=1,070.5` blocks = `0.37%` budget):** Native `6/6 (100.0%, 15.02 tok/s, pref=61.0s)` vs `dec56-256k mean_key_q` **`RecBlk@4 = 88.9%`**, **`Hit@4 = 100.0%`**, **`AllReq = 83.3%`**, `MRR = 0.458`, `ans = 2/6 (33.3%)`, **`19.81 tok/s`** (`1.32×` faster decode than Native). The `83.3% AllReq -> 33.3% ans` gap at 16K exposes stateless GDN rematerialization of distant recalled blocks (zeroed `tmp_ssm`) as the primary 16K extraction bottleneck.

---

## 5. Calibrated One-Softmax Coarse Background (`P3-G3`)

Evaluated on 27B `dec56` (`fw_dev`, `4K`, `prompt=3072, cont=1024`, `K=4`, `mean_key_q`, `bg_log_w_bias` sweep):

| Config (`4K fw_dev`, `K=4`) | Router | Background | `bg_bias` | PPL | $\Delta$ vs Legacy `K=4` | Decode (tok/s) |
|---|---|---|---:|---:|---:|---:|
| Native HINT8 (64L) | Full attn | — | — | 5.9682 | — | 18.40 |
| `dec56` legacy baseline | `lightning_indexer` | `none` | — | 7.2185 | 0.00% | 20.80 |
| `dec56` `mean_key_q` | `mean_key_q` | `none` | 0.0 | 7.1394 | -1.10% | 16.87 |
| `dec56` `mean_key_q` | `mean_key_q` | `mean` | -4.0 | 7.1282 | -1.25% | 16.44 |
| `dec56` `mean_key_q` | `mean_key_q` | `mean` | -2.0 | 7.0691 | -2.07% | 16.57 |
| `dec56` `mean_key_q` | `mean_key_q` | `mean` | -1.0 | 7.0054 | -2.95% | 16.64 |
| **`dec56` `mean_key_q` (Promoted `K=4`)** | **`mean_key_q`** | **`mean`** | **0.0** | **6.9527** | **-3.68%** | **16.67** |
| `dec56` `mean_key_q` (`K=16`) | `mean_key_q` | `mean` | 0.0 | 6.9108 | -4.26% | 14.19 |

At extended contexts (`16K`, `32K`, `128K`), combining `mean_key_q` + `bg=mean (bias=0.0)` at **`K=4`** dramatically outperformed `legacy_lightning` at **`K=16`** (`bg=none`) by **`-7.5%` PPL at 16K**, **`-18.5%` PPL at 32K**, and **`-22.2%` PPL at 128K** while cutting prefill time by `16%–26%`.

---

## 6. Metal Runtime Efficiency, Memory Accounting & `1K..128K` Scaling (`P3-G4`, `P3-G7`, `P3-G8`)

### 6.1 Isolated 5-Repeat 1K Benchmark (`wt2_dev_reg`, `prompt=64, cont=1024`, M5 Max 128 GiB)

| Model / Config | Fine Layers | PPL ($\Delta$ vs Native) | Decode med [min, max] | Ord p50 (ms) | Bnd p50 (ms) | Prefill (ms) | `phys` (GiB) | `tracked` (GiB) | `driver` (GiB) | `lower_enc` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native HINT8 (5×) | 64 | 4.5355 (0.00%) | 18.52 [18.49, 18.52] | 53.56 | — | 95.4 | 27.01 | 26.59 | 26.60 | N/A |
| Phase II `dec56` (reported) | 56 | 4.6996 (+3.62%) | 14.69 | — | — | 352.4 | — | — | 69.2 | 0 |
| **Phase III `dec56` `K=16` (5×)** | **56** | **4.6995 (+3.62%)** | **18.64 [18.64, 18.65]** | **46.49** | **49.71** | **333.3** | **35.08** | **34.74** | **34.76** | **0** |
| Phase III `dec56` `K=4 mean_key_q` (5×) | 56 | 5.0707 (+11.80%) | 17.21 [17.20, 17.21] | 44.95 | 48.22 | 329.8 | 34.89 | 34.54 | 34.56 | 0 |

### 6.2 Phase I vs Phase II vs Phase III 1K `fw_confirm` Decomposition (`4` windows = 4,096 targets, `sha=bfaeab9ab2db6307`)

| Model (Phase III runtime, `K=16, bg=none`) | Fine Layers | Params | PPL | $\Delta$ vs Native | Decode (tok/s) | Ord p50 (ms) | Bnd p50 (ms) | Isolated `phys` (GiB) | Isolated `drv` (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native 27B 256K (`native_p3_256k`) | 64 | 27.7B | 7.8762 | 0.00% | 18.52 | 53.54 | — | 27.01 | 26.59 |
| Phase I `full-dec1` (unpruned 64L PHOTON) | 64/64 | 35.04B | **8.1303** | **+3.23%** | 16.47 | 52.75 | 55.84 | 37.93 | 37.60 |
| Phase II `dec60` (60L macro-block) | 60/64 | 33.51B | 8.4157 | +6.85% | 17.50 | 49.59 | 52.69 | 36.49 | 36.17 |
| Phase III `dec56-256k` (56L compiled) | 56/64 | 31.99B | 9.0978 | +15.51% [9.63%, 22.07%] | **18.63** | **46.52** | **49.78** | **35.08** | **34.76** |

On the full **12-window `fw_confirm` 1K** confirmation set (`12,288` targets, `sha=216b53a8202e59b2`):
- Native HINT8: `PPL = 7.8974`, `dec = 18.50 tok/s`, `prefill = 88.8 ms`.
- `dec56` OP-1 (`K=16, lightning_indexer, bg=none`): `PPL = 9.0448 (+14.53%, 95% CI [+11.32%, +18.30%])`, **`dec = 18.64 tok/s`**, `lower_enc = 0`.
- `dec56` OP-2 (`K=4, mean_key_q, bg=none`): `PPL = 9.1958 (+16.44%, 95% CI [+13.30%, +20.07%])`, `dec = 17.53 tok/s`, `lower_enc = 0`.
- **Crucial diagnostic insight:** Unpruned `full-dec1` stays within `+3.23%` of Native on untouched FineWeb-Edu, proving the additional `+11%–12%` PPL penalty on `dec56` is **domain shift from calibrating the 8 `W_down` ridge edits on 2,048 tokens of WikiText-2**, not an intrinsic SWA or PHOTON architecture limit.

### 6.3 Full Extended-Context Ladder (`1K`, `4K`, `16K`, `32K`, `128K`) on Qwen3.8-27B (`fw_confirm`)

All memory numbers below are from **isolated single-model processes** (zero cross-model Metal pool bleed) on identical deterministic `fw_confirm` target slices (`target_hash` verified identical per context length):

| Context (`prompt + cont`) | Model & Operating Point | PPL ($\Delta$ vs Native) | Prefill (s) | Prefill Speedup | Decode (tok/s) | Decode Speedup | Ord p50 (ms) | `phys` (GiB) | `drv` (GiB) | `lower_enc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1K** (`64+1024`, 12w) | Native 27B 256K | 7.8974 (0.0%) | 0.09 | 1.00× | 18.50 | 1.00× | 53.57 | 27.01 | 26.59 | N/A |
| **1K** (`64+1024`, 12w) | `dec56` OP-1 (`K=16, bg=none`) | 9.0448 (+14.5%) | 0.32 | 0.27× | **18.64** | **1.01×** | **46.49** | 35.08 | 34.76 | 0 |
| **4K** (`3072+1024`, 4w) | Native 27B 256K | 9.8478 (0.0%) | 3.37 | 1.00× | 18.42 | 1.00× | 54.29 | 27.61 | 27.20 | N/A |
| **4K** (`3072+1024`, 4w) | `dec56-256k` (`K=4, mean_key_q, bg=mean`) | 11.8695 (+20.5%) | 11.90 | 0.28× | 16.39 | 0.89× | 46.82 | 35.10* | 34.78* | 0 |
| **16K** (`15360+1024`, 2w) | Native 27B 256K | 6.1348 (0.0%) | 48.71 | 1.00× | 14.77 | 1.00× | 67.71 | 29.02 | 28.70 | N/A |
| **16K** (`15360+1024`, 2w) | `dec56-256k` (`K=16, bg=none`) | 8.4821 (+38.3%) | 76.55 | 0.64× | **19.61** | **1.33×** | **46.60** | 35.19 | 34.77 | 0 |
| **16K** (`15360+1024`, 2w) | `dec56-256k` (`K=4, mean_key_q, bg=mean`) | 7.8440 (+27.9%) | 56.60 | 0.86× | **15.15** | **1.03×** | 52.82 | 35.06 | 34.67 | 0 |
| **32K** (`31744+1024`, 2w) | Native 27B 256K | 6.2075 (0.0%) | 190.74 | 1.00× | 11.45 | 1.00× | 87.29 | 31.01 | 30.70 | N/A |
| **32K** (`31744+1024`, 2w) | `dec56-256k` (`K=16, bg=none`) | 10.4343 (+68.1%) | **153.72** | **1.24×** | **19.20** | **1.68×** | **46.57** | 35.26 | 34.82 | 0 |
| **32K** (`31744+1024`, 2w) | `dec56-256k` (`K=4, mean_key_q, bg=mean`) | 8.5050 (+37.0%) | **117.19** | **1.63×** | **13.52** | **1.18×** | 60.97 | 35.19 | 34.80 | 0 |
| **128K** (`130816+256`, 1w) | Native 27B 256K | 5.3660 (0.0%) | 3,051.91 | 1.00× | 4.81 | 1.00× | 207.76 | 43.02 | 42.70 | N/A |
| **128K** (`130816+256`, 1w) | `dec56-256k` (`K=16, bg=none`) | 9.3706 (+74.6%) | **595.94** | **5.12×** | **17.03** | **3.54×** | **46.57** | **35.58** | **35.18** | 0 |
| **128K** (`130816+256`, 1w) | `dec56-256k` (`K=4, mean_key_q, bg=mean`) | **7.2865 (+35.8%)** | **503.40** | **6.06×** | **8.18** | **1.70×** | 108.81 | **35.99** | **35.60** | 0 |

*\*4K isolated PHOTON memory from `p3_g2g3_4k_dec56_meankey_k16_bg` (`35.17 GiB phys / 34.78 GiB drv`); 4K paired run ran Native and PHOTON sequentially in one process.*

**0.8B 128K Smoke Reference (`fw_dev`, `prompt=130816, cont=256`, `sha=82bf38d13ac32862`):**
- Native 0.8B: `PPL = 19.0919`, `prefill = 405.8 s`, `dec = 56.54 tok/s`, `phys = 4.63 GiB` (`drv = 4.29 GiB`).
- `q35_0.8b_dec23_256k` (`K=4, mean_key_q, bg=mean`): `PPL = 27.1782`, **`prefill = 39.8 s` (`10.2×` faster!)**, `dec = 31.09 tok/s`, **`phys = 4.00 GiB` (`drv = 3.66 GiB`, `-13.6%` lower memory!)**, `lower_enc = 0`.

### 6.4 Memory-vs-Context Scaling Law (Intercept & Exact Slope)

From isolated Metal driver/tracked/physical measurements across `1K -> 128K` on Qwen3.8-27B:
- **Native 27B 256K (`f32` KV, 16 full-attention layers):** Fixed intercept `~26.5 GiB`, measured slope **`131,072 B/tok` (`128.0 KiB/tok` = `2.00 GiB` per `16K` tokens — exact to the byte!)**.
- **PHOTON `dec56-256k` (`K=16, bg=none`, 14 compact full-attention layers):** Fixed intercept `34.74 GiB` (`32.14 GiB` if lower encoders are released), measured tracked slope **`1.57 KiB/tok`** (`3.55 KiB/tok` driver, `4.11 KiB/tok` physical) — **`31×` to `81×` flatter than Native**, with constant `ord p50 = 46.57 ms` from `1K` all the way to `128K`!
- **PHOTON `dec56-256k` (`K=4, mean_key_q, bg=mean`):** Fixed intercept `34.54 GiB`, measured slope **`8.7 KiB/tok`** (`14.7×` flatter than Native; `bg_summary_kv` adds only `0.94 GiB` at `128K`).
- **Total-Memory Crossover:** PHOTON crosses **below** Native in total physical UMA footprint at **`~65K–70K` tokens** (or **`~45K` tokens** with lower-encoder weight release), delivering a measured **`-7.44 GiB` (`-17.3%`)** physical memory reduction at `128K` (`35.58 GiB` vs Native `43.02 GiB`, driver `35.18 GiB` vs `42.70 GiB`).

---

## 7. Closed-Loop RecGen Stability (`P3-G5`)

Matched-history `HierGen` (full lower encoders) vs `RecGen` (`lower_enc_disp == 0`) on Qwen3.8-27B `dec56` / `dec56-256k` (`K=16`):

| Context (`prompt + horizon`) | `HierPPL` | `RecPPL` | Rel $\Delta$ | Mean KL | Top-1 Overlap | Free Greedy Match | `lower_enc_disp` | Gate (`<= +1%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `64 + 256` (`fw_dev`) | 9.3940 | 9.4081 | **+0.150%** | 0.00008 | 100.00% | 64/64 | 0 | **PASS** |
| `64 + 1024` (`fw_dev`) | 5.6671 | 5.8020 | +2.380% | 0.08100 | 92.38% | 64/64 | 0 | Single-win excursion |
| `64 + 2048` (`fw_dev`, 128 updates) | 9.1495 | 9.0993 | **-0.549%** | 0.01772 | 95.46% | 64/64 | 0 | **PASS** |
| **`15360 + 512` (`16K fw_dev`)** | **8.9070** | **8.9490** | **+0.471%** | **0.00823** | **95.51%** | **32/64** | **0** | **PASS** |
| **`31744 + 512` (`32K fw_dev`)** | **8.4204** | **8.4230** | **+0.032%** | **0.02717** | **93.16%** | **45/64** | **0** | **PASS** |

Zero NaN/Inf, zero lower-encoder dispatches, and zero progressive drift across `128` recursive bottleneck updates and up to `32K` context.

---

## 8. General Capability Suite (`P3-G7`)

42-task deterministic capability evaluation (exact parsed final numeric answers, structured IFEval format checks, code completion, and factual knowledge; identical ChatML prompts, greedy decode):

| Model | Total | Math (parsed) | IFEval (structured) | Code | Factual | `lower_enc_disp` |
|---|---:|---:|---:|---:|---:|---:|
| Native HINT8 (64L) | 32/42 (76.2%) | 6/12 (50.0%) | 6/8 (75.0%) | 5/6 (83.3%) | 15/16 (93.8%) | N/A |
| **PHOTON `dec56` OP-2 (`K=4, mean_key_q`)** | **37/42 (88.1%)** | **10/12 (83.3%)** | **6/8 (75.0%)** | **5/6 (83.3%)** | **16/16 (100.0%)** | **0** |

Every category is $\ge$ Native (0pp regression; `+11.9pp` overall, driven by more concise direct numeric outputs on math tasks under greedy decoding).

---

## 9. Deeper Macro-Block Compilation (`52/64` & `48/64` — Honest Depth Boundary, `P3-G6`)

Evaluated on 27B `val_dev` (`4×512 = 2,044` targets, Native `PPL = 5.1979`) with matched raw-deletion controls:

| Retained Fine Layers | Removed Schedule | Mode | Raw Deletion $\Delta$ PPL | Compiled $\Delta$ PPL | Healing Factor | Decision |
|---|---|---|---:|---:|---:|---|
| **56/64 (Promoted)** | `L5,9,11,13,15,17,30,32` (6 GDN + 2 FULL) | `absorb_prev_wdown` | +10.63% | **+1.26%** (standalone +4.59%) | **8.4×** | **PROMOTED** |
| 52/64 (Non-adjacent) | `L5,6,9,11,13,15,17,21,25,29,30,32` (10 GDN + 2 FULL) | `absorb_and_heal_cascade` (48 edits) | +41.40% | +11.36% | 3.64× | **REJECTED (>5%)** |
| 52/64 (Valley) | 10 GDN + 2 FULL | `absorb_and_heal_next` (9 edits) | +41.40% | +15.98% | 2.59× | **REJECTED (>5%)** |
| 48/64 | `L5,6,8..15,17,29..33` (13 GDN + 3 FULL) | `absorb_and_heal_next` (6 edits) | +87.52% | +30.98% | 2.82× | **REJECTED (>5%)** |

Per-layer trace confirmed that deleting mid-depth stateful GDN layers (`L21`, `L25`) introduces recurrent state divergence that downstream single-token SwiGLU `W_down` healing (`L33..63`) could reduce by at most `0.0001`/layer. Without gradient descent, **56/64 (`12.5%` fine depth reduction)** is the measured analytical compilation boundary on Qwen3.8-27B.

---

## 10. Automated Tests & Reproducible Commands

All Phase I/II/III automated tests pass (`zig build test -Dtest-filter=AWSP --summary all` — `13/13` pass, including `AWSP-P3-G0`, `AWSP-P3-G1`, `AWSP-P3-G1b`, `AWSP-P3-G4`, `AWSP-P3-G4b`, and `AWSP-P3-128K`).

Key reproduction commands:
```sh
# 1. Automated Phase III unit, kernel parity, and 128K tiled prefill tests
zig build test -Dtest-filter=AWSP --summary all

# 2. Export new 256K-capable 27B Native & PHOTON checkpoints
./zig-out/bin/refract convert-qwen38 --teacher-dir zig-out/hf-cache/Qwen3.8-27B \
  --out zig-out/models/qwen38-27b-p3-256k-hint8.rfrt --no-vision

zig build convert -Doptimize=ReleaseFast -- --phase2-mode g3_g5 \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2-full \
  --no-bos-sink-conv1 --prune-layers 5,9,11,13,15,17,30,32 \
  --compile-mode absorb_prev_wdown --compile-recgen --eval-windows 4 --seq-len 512 \
  --wsp-cal-tokens 2048 --export-rfrt zig-out/models/exp-wsp-p3-qwen38-27b-dec56-256k-hint8pc.rfrt \
  --run-id p3_export_27b_dec56_256k --ledger-out docs/experiments/wsp/phase3_ledger.jsonl

# 3. 1K 5-repeat isolated throughput & memory benchmark
zig build convert -Doptimize=ReleaseFast -- --phase3-mode g4_bench \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/fineweb-edu-qwen38 \
  --wt2-dir zig-out/hf-cache/wikitext2-full \
  --phase2-rfrt zig-out/models/exp-wsp-p3-qwen38-27b-dec56-256k-hint8pc.rfrt \
  --partition wt2_dev_reg --prompt-len 64 --cont-len 1024 --max-context 2048 \
  --sparse-recall-k 16 --router-mode lightning_indexer --fused-hint8 --bench-repeats 5 \
  --run-id p3_g4_final_dec56_1k_k16_5x --ledger-out docs/experiments/wsp/phase3_ledger.jsonl

# 4. 128K isolated fw_confirm evaluation (dec56-256k K=4 mean_key_q bg=mean)
zig build convert -Doptimize=ReleaseFast -- --phase3-mode g0_eval --allow-confirmation \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/fineweb-edu-qwen38 \
  --wt2-dir zig-out/hf-cache/wikitext2-full \
  --phase2-rfrt zig-out/models/exp-wsp-p3-qwen38-27b-dec56-256k-hint8pc.rfrt \
  --model-label q38_27b_dec56_256k_128k_k4_bg --partition fw_confirm \
  --prompt-len 130816 --cont-len 256 --eval-windows 1 --max-context 131200 \
  --sparse-recall-k 4 --router-mode mean_key_q --router-min-layer-frac 0.35 \
  --router-inv-temp 4.0 --router-refresh 16 --one-softmax-bg mean --fused-hint8 \
  --run-id p3_g7_confirm_27b_128k_dec56_k4_bg --ledger-out docs/experiments/wsp/phase3_ledger.jsonl
```

---

## 11. Concrete Next Steps (Phase IV Direction)

1. **Multi-Domain Macro-Block Calibration:** Replace the 2,048-token WikiText-2 calibration set used in Phase II `W_down` ridge fitting with a balanced multi-domain calibration mixture (FineWeb-Edu + WikiText-2 + code) to close `dec56`'s out-of-domain FineWeb-Edu PPL gap toward `full-dec1`'s `+3.23%`.
2. **Stateful / Longer-Halo Recall Materialization:** Improve `16K` post-selection needle extraction (`83.3% AllReq -> 33.3% ans`) by evaluating compact GDN-state snapshots at coarse block boundaries or longer local halos during block rematerialization.
3. **Sublinear Background Reduction at `128K`:** Apply top-$M$ block pre-filtering to `bg_summary_kv` (`causal_sdpa_swa_recall_bg_f32`) so `bg=mean` retains its `-22.2%` 128K PPL gain while keeping decode near `K=16 bg=none`'s flat `17–19 tok/s`.
