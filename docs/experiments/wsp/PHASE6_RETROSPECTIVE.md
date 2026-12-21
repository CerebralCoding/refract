# REFRACT — Analytical PHOTON Conversion, Phase VI Retrospective Audit

- **Audited Baseline (`exp/wsp` final tip):** `4121cc217ae6dc255d86a60b6c280e3888d6585c`
- **Main Baseline (`main`):** `b0c35c74cd80407a67392012586a0327f12ceb82`
- **Phase VII Merge Commit (`exp/wsp-phase7`):** `c962a68b3929dccee956aa1ead952cfc215f9310`
- **Phase VI Build Source (`build_git_sha`):** `685daf046a320209ba687918945663d5c9997e0d` (`zig build convert -Doptimize=ReleaseFast`)
- **Audit Scope:** Read-only cryptographic verification of all immutable Phase I–VI artifacts and local disk assets, full statistical reproduction of the 21-record `phase6_ledger.jsonl` against the sealed `0444` holdout manifest, and root-cause catalog of Phase VI discrepancies feeding Phase VII (`G1`–`G5`). No historical Phase I–VI artifact was modified.

---

## 1. Immutable Artifact & Hash Verification

All expected Phase VI Git commits, all 21 immutable Phase I–V files (`SPEC.md` through `phase5_promotion_lock.json`), all 5 committed Phase VI files, and all local disk binaries, checkpoints, and sealed corpus assets match their pinned SHA-256 digests identically.

| Artifact | Path / Scope | Verified SHA-256 | Status |
|---|---|---|---|
| Final Phase VI Ledger (`21` rows) | `docs/experiments/wsp/phase6_ledger.jsonl` | `65339d0825e6cdb9e1ff04c2047307867a5e858d5c0dfa5de2eb1b611ca494df` | **MATCH** |
| Lock v3 File (`schema_version=3`) | `docs/experiments/wsp/phase6_promotion_lock.json` | `57c1aa0190771c846e6fbae6a57bbbd2a96e4d84e3747063c26fdb2f8b53b9ea` | **MATCH** |
| Lock v3 Canonical Spec (`49` `op` fields) | `phase6_promotion_lock.json` `.spec` | `26dba69729a83dc687ed34fe8dd5d6d6279e3cb219561c204e1f94784bc035bb` | **MATCH** (`lock_v3_verify --p6-strict-v3` PASS) |
| Phase VI Corpus Manifest | `docs/experiments/wsp/phase6_corpus_manifest.json` | `e91f1d293a0c978f1021ca261644216ef22fb709b7264ed6ac38391d297e15ca` | **MATCH** |
| Phase VI Control Manifest | `docs/experiments/wsp/phase6_control_manifest.json` | `f3e1c827b631f08612a9c0e38554c057f973be12ad0628d0ff0b053ae4fcb07b` | **MATCH** |
| Phase VI Specification | `docs/experiments/wsp/PHASE6_SPEC.md` | `727e99cd40380946a6793f9538717895c4554d5ab76413b23d16d2ef17bac717` | **MATCH** (`PHASE6_REPORT.md` absent) |
| Phase I–V Historical Files (`21/21`) | `docs/experiments/wsp/{SPEC..phase5_promotion_lock.json}` | Matches `phase6_control_manifest.json` byte-for-byte | **MATCH** |
| Frozen Confirmation Binary | `zig-out/bin/refract-convert-p6-active` (`12,633,008 B`) | `4f0bfd19a93d95255b5e24f16e62ac96870a04d74eab5ede32f587908a35170f` | **MATCH** |
| Native 27B Control RFRT | `zig-out/models/qwen38-27b-p3-256k-hint8.rfrt` (`30.20 GB`) | `241408526471775de2623712fac47170254e2a317bd7b3c804d5efd5d7a10f46` | **MATCH** |
| Candidate 27B PHOTON RFRT | `zig-out/models/exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt` (`39.84 GB`) | `c06c66ff0607b505f10a780135eda7dea528a8158fabc71fcdd6747fdcdc2ce5` | **MATCH** |
| Sealed Holdout Manifest (`0444`) | `zig-out/phase6-corpus/phase6_holdout_manifest.json` | `fd3345464d9f7b37327c9c0091d8e2cca7eb9ebd4f82043859f99e5002b41ed9` | **MATCH** |
| Corpus Tokens / Role Masks / Sources | `zig-out/phase6-corpus/{tokens.bin,role_masks.bin,sources.json}` | `af9df969...` / `a3b41193...` / `7dcda7b6...` | **MATCH** |
| HF Tokenizer / Config / Chat Template | `zig-out/hf-cache/Qwen3.8-27B/{tokenizer,tokenizer_config,chat_template,config}` | `0997f410...` / `207c03c4...` / `af16f654...` / `191e0af2...` | **MATCH** |

---

## 2. Honest Phase VI Per-Gate Verdicts (`P6-G0` – `P6-G7`)

| Gate | Scope | Verdict | Audited Evidence & Gaps |
|---|---|---|---|
| **P6-G0** | Preflight, Schema v4 disjoint corpus, telemetry, stats, Lock v3 code | **PASS (with cap-band caveat)** | Zero leak across `73.59M` prior tokens (`3.43M` winnow fingerprints), `0` packed windows (`144` contiguous holdout windows), `0444` seal verified. Caveat: Capability v2.2 failed its `[25%, 90%]` / `<=10%` truncation band calibration on dev (`40` tasks) and holdout (`240` tasks). |
| **P6-G1** | Causal counterfactual oracle (`DD..OB`) & additive mass decomposition | **UNCOMMITTED DEV ONLY** | No committed ledger records; `2` uncommitted dev files exist locally (`zig-out/phase6_g1_*_ledger.jsonl`, `16` rows). |
| **P6-G2** | Option G2-B two-stage GPU router (`p6_g2b_ckv_i8`) | **UNCOMMITTED DEV ONLY** | No committed dev records (`6` uncommitted dev files in `zig-out/phase6_g2_*`). Holdout 16K needles (`75.0%` vs `78.1%` Nat `i8`) and 16K PPL (`+2.24%`) confirmed short/mid-range efficacy, but Stage-1/Stage-2 eviction contamination degraded `32K`–`128K`. |
| **P6-G3** | Bounded 1 GiB INT8 KV cache (`causal_salience_hybrid`) & `hier_adaptive` BG | **UNCOMMITTED DEV ONLY / HOLDOUT FAIL (`>=32K`)** | Uncommitted `zig-out/phase6_g3_32k_128k_dev_ledger.jsonl` (`6` rows) showed `causal_salience_hybrid` (`5.8054`) trailing `stratified_coverage` (`5.7459`) on 128K dev (`n=1`). Sealed holdout failed `+5%` NI at `32K` (`+5.35%`), `64K` (`+20.54%`), and `128K` (`+36.76%`). |
| **P6-G4** | Causal streaming invariance & decoupled `M_tile=64 × Q_route=16` prefill | **UNCOMMITTED DEV ONLY (4K ONLY)** | Uncommitted `zig-out/phase6_g4_stream_shared_verify_ledger.jsonl` (`4` rows) verified `rt_sync=0` and `chunk_512 == chunk_1024`, but only on `4k` `window_idx=0` (not `16k`) with `kl_vs_mono=2.83e-4` (`max_abs_logit_diff=0.167`), not bit-identical to monolithic. |
| **P6-G5** | Nested RecGen `H=64..2048`, Native chunk sweep, Capability v2.2 calibration | **MIXED** | Native chunk sweep (`256/512/1024`) bit-exact on dev (`6` uncommitted rows). RecGen `4k H=2048` passed on holdout, but `16k` RecGen was never run. Capability v2.2 failed `all_in_band` on both dev and holdout. |
| **P6-G6** | Immutable 49-field Lock v3 seal & fail-closed confirmation dispatch | **PASS (with `max_context` caveat)** | `canonical_sha256` verified independently and by frozen binary. Caveat: lock binds `op.max_context=131072` while runtime silently overrides to `131,648` for 128K scoring (§4.3). |
| **P6-G7** | One-shot locked confirmation (`phase6_ledger.jsonl`, `21` records) | **NO-GO / PARTIAL FAIL** | **PASS:** `1k` (`-0.47%`), `4k` (`+0.61%`), `16k` (`+2.24%`, os95 `+2.80% <= 5%`), 16K hard needles (`-3.12pp`, `p=0.508`), overall Capability (`+2.08pp`, `p=0.458`), `4k H=2048` RecGen (`-0.0003%`). **FAIL:** `32k` (`+5.35%`), `64k` (`+20.54%`), `128k` (`+36.76%`) PPL; missing `PHASE6_REPORT.md`, `32k`–`128k` needles, `16k` RecGen, high-water memory fields, and accurate cache/miss counters. |

---

## 3. Reproduced Sealed Holdout Results (`phase6_ledger.jsonl`, `21` Rows)

### 3.1 Perplexity, Speed & Memory (`16` PPL Rows; Official Paired Group & Domain Bootstrap)

Recomputed directly from `phase6_ledger.jsonl` paired with `zig-out/phase6-corpus/phase6_holdout_manifest.json` using the exact `phase6_stats.zig` SplitMix64 cluster bootstrap (`B = 10,000`, `seed = 2026_1217_0601`) and exact $G^G$ enumeration where $G \le 5$. Every holdout window has a unique `group_keys` within its suite (`G = N`). Because `phase6_stats.zig` imports the 6-domain `DomainKind` (collapsing `dolma_books` + `scientific_papers` into `dolma_prose`) while the Phase VI manifest defines 7 domains, both macro estimates are reported.

| Suite (`N=G`) | Primary Nat | Nat PPL | Cand PPL | **Micro Δ PPL** (`95% CI`, `os95_hi`) | **Macro-7dom / Macro-6dom** | `+5%` NI | Prefill Nat → Cand (`×`) | Decode tok/s Nat → Cand (`×`) | `phys` GiB Nat → Cand |
|---|---|---:|---:|---|---|---|---:|---:|---:|
| **`1k`** (`42`) | `f32` | `5.3358` | `5.3108` | **`-0.47%`** `[-1.54, +0.13]` (`+0.11%`) | `-0.75%` / `-0.91%` | **PASS** | `0.79s → 4.87s` (`0.16×`) | `18.56 → 17.02` (`0.92×`) | `27.46 → 28.34` |
| **`4k`** (`42`) | `f32` | `5.7975` | `5.8329` | **`+0.61%`** `[+0.36, +0.87]` (`+0.83%`) | `+0.53%` / `+0.52%` | **PASS** | `4.90s → 20.54s` (`0.24×`) | `18.34 → 16.30` (`0.89×`) | `27.75 → 28.40` |
| **`16k`** (`24`) | `f32` | `8.3328` | `8.5196` | **`+2.24%`** `[+1.59, +2.92]` (`+2.80%`) | `+2.19%` / `+2.21%` | **PASS** | `49.7s → 85.6s` (`0.58×`) | `14.56 → 15.74` (`1.08×`) | `29.24 → 28.91` |
| **`32k`** (`15`) | `f32` | `9.3854` | `9.8873` | **`+5.35%`** `[+4.03, +6.73]` (`+6.51%`) | `+5.45%` / `+5.36%` | **FAIL** | `183.2s → 175.4s` (`1.04×`) | `11.30 → 15.32` (`1.36×`) | `31.24 → 29.62` |
| **`64k`** (`12`) | `i8` | `6.4707` | `7.7999` | **`+20.54%`** `[+9.70, +41.25]` (`+39.10%`) | `+22.75%` / `+28.10%` | **FAIL** | `596.6s → 350.7s` (`1.70×`) | `9.22 → 15.84` (`1.72×`) | `29.22 → 30.06` |
| **`128k`** (`9`) | `i8` | `6.2390` | `8.5328` | **`+36.76%`** `[+17.34, +70.00]` (`+64.10%`) | `+81.11%` / `+92.12%` | **FAIL** | `2373.7s → 722.7s` (`3.28×`) | `5.79 → 14.55` (`2.51×`) | `31.26 → 30.95` |

- **Secondary Native `i8` controls (`1k`–`32k`):** Native `i8` vs `f32` PPL drift is negligible (`+0.31%`, `+0.00%`, `+0.01%`, `-0.02%`), while `i8` trims Native memory (`27.32`, `27.32`, `27.70`, `28.20 GiB`) and speeds prefill/decode (`16k`: `43.4s`, `15.34 tok/s`; `32k`: `155.8s`, `12.48 tok/s`). Against Native `i8`, Candidate is still slower on prefill at `32k` (`0.89×`) and heavier in `phys_bytes` on `1k`–`64k`, only undercutting Native `i8` `phys_bytes` at `128k` (`-0.31 GiB`).
- **1K Chat Assistant-Only PPL (`1,974` tokens across `4` chat windows):** Native `f32` `8.1701`, Native `i8` `8.4348`, Candidate `7.7011` (`-5.74%` vs `f32`).
- **Per-Domain Breakdown (`1k`–`128k`, 7-domain manifest):**
  - `1k`: `fineweb_edu` (`G=7`) `-0.07%`, `dolma_books` (`G=7`) `+0.34%`, `scientific_papers` (`G=7`) `+0.10%`, `code` (`G=5`) `-0.10%` (exact $5^5$ os95 `+0.29%`), `math` (`G=6`) `+0.12%`, `chat` (`G=4`) `-5.60%` (exact $4^4$ os95 `-0.23%`), `multilingual` (`G=6`) `+0.09%`.
  - `4k`: `fineweb_edu` (`G=13`) `+0.87%`, `dolma_books` (`G=12`) `+0.17%`, `scientific_papers` (`G=12`) `+0.92%`, `math` (`G=4`) `+0.14%` (exact $4^4$ os95 `+0.65%`), `multilingual` (`G=1`) `+0.53%`.
  - `16k`: `fineweb_edu` (`G=11`) `+1.88%`, `dolma_books` (`G=10`) `+2.72%`, `scientific_papers` (`G=3`) `+1.95%` (exact $3^3$ os95 `+2.74%`).
  - `32k`: `fineweb_edu` (`G=7`) `+5.53%`, `dolma_books` (`G=6`) `+4.97%`, `scientific_papers` (`G=2`) `+5.85%` (exact $2^2$ os95 `+7.92%`).
  - `64k`: `fineweb_edu` (`G=3`) `+44.67%` (exact $3^3$ os95 `+98.67%`), `dolma_books` (`G=7`) `+13.72%` `[+10.43, +17.56]`, `scientific_papers` (`G=2`) `+12.43%` (exact $2^2$ os95 `+17.63%`).
  - `128k`: `fineweb_edu` (`G=1`) `+197.41%`, `dolma_books` (`G=7`) `+18.85%` `[+14.36, +24.00]`, `scientific_papers` (`G=1`) `+68.07%`.
- **Extreme Outlier Sensitivity (`CFR-2024-title24-vol4`):** One low-entropy USGPO document drives the worst window on both `64k` (`idx=3`: `0.1016 → 1.0962 nats`, `+170.35%`) and `128k` (`idx=0`: `0.0194 → 1.1093 nats`, `+197.41%`). Excluding it still leaves massive `+5%` NI failures: `64k` (`N=11`) **`+12.01%`** `[+8.90, +15.43]` (os95 `+14.84%`) and `128k` (`N=8`) **`+24.11%`** `[+15.47, +36.87]` (os95 `+34.57%`).

### 3.2 16K Hard Needles (`2` Rows, `96` Holdout Trials)

- **Accuracy:** Native `i8` **`75/96`** (`78.12%`, CP95 `[68.53%, 85.92%]`) vs Candidate **`72/96`** (`75.00%`, CP95 `[65.12%, 83.28%]`).
- **Paired Verification (`pass_mask` exact match):** `n11=69`, `n10(nat_only)=6`, `n01(cand_only)=3`, `n00=18` → Newcombe Method 10 **`-3.125 pp`** `[-9.802, +3.445]` (one-sided 95% lower `-8.678 pp`), exact two-sided McNemar **`p = 0.507812`** (matches ledger).
- **Recall & Latency:** `prefill_rec=0.9533`, `prefill_all_req=0.7812`, `decode_union_rec=0.9732`, `decode_union_all_req=0.8750`, `decode_min_rec=0.8809`; note these were measured via last-layer `activeRecallBlocks()`, not all 16 full-attention layers. Mean prefill was `2.10×` slower than Native `i8` (`81.59s` vs `38.77s`); mean decode was `774.7ms` vs `761.0ms`.
- **Category Weaknesses:** Both arms failed `aggregation_math` (`1/12` each); Candidate dropped on `multi_needle_spread` (`2/12` vs Native `5/12`) while gaining on `single_opaque` (`12/12` vs `10/12`). No `32K`/`64K`/`128K` needles were run.

### 3.3 Capability v2.2 (`2` Rows, `240` Holdout Tasks; Missing Paired Stats Recomputed)

Because Native and Candidate were invoked separately, the ledger omitted the `paired` object on row 16. Recomputing paired statistics directly from the two 240-bit `pass_mask` strings:

| Category (`n=60` each) | Native `i8` Pass (Trunc) | Candidate Pass (Trunc) | `n11 / n10 / n01 / n00` | **Newcombe Δ (`95% CI`)** | Exact McNemar `p` | Calibration Band (`[25%,90%]`, `<=10%` trunc) |
|---|---:|---:|---|---|---:|---|
| `math` | `58/60` (`2`) | `56/60` (`4`) | `55 / 3 / 1 / 1` | `-3.33 pp` `[-12.58, +5.15]` | `0.6250` | **FAIL** (both ceiling-trapped) |
| `code_reasoning` | `50/60` (`10`) | `60/60` (`0`) | `50 / 0 / 10 / 0` | `+16.67 pp` `[+7.17, +28.03]` | `0.0020` | **FAIL** (Nat `16.7%` trunc; Cand `100%` ceiling) |
| `instruction_following` | `47/60` (`11`) | `44/60` (`13`) | `38 / 9 / 6 / 7` | `-5.00 pp` `[-17.91, +8.06]` | `0.6072` | **FAIL** (both excessive trunc: `18.3%` / `21.7%`) |
| `long_grounded_qa` | `59/60` (`1`) | `59/60` (`1`) | `59 / 0 / 0 / 1` | `0.00 pp` `[-6.62, +6.62]` | `1.0000` | **FAIL** (both `98.3%` ceiling-trapped) |
| **Overall (`240`)** | **`214/240`** (`24`) | **`219/240`** (`18`) | **`202 / 12 / 17 / 9`** | **`+2.08 pp` `[-2.48, +6.73]`** (`os95_lo -1.72`) | **`0.4583`** | **`all_in_band = false`** (dev & holdout) |

### 3.4 Nested RecGen vs HierGen (`1` Row: `p6_g7_confirm:recgen_4k_h2048`)

- **Scope Discrepancy:** Executed on **`suite="4k"`, `prompt_len=2560`, `n_windows=42`** (not `16k` as documented in `PHASE6_SPEC.md` §5.4).
- **Result (`PASS`):** Exact first-target parity (`mean_kl=0.0`, `max_abs_logit_diff=0.0`, `top1=1.0`), `lower_enc_disp=0`, `non_finite_count=0`. Across `H = 64, 256, 512, 1024, 2048`, relative PPL stayed within **`-0.0498%` to `-0.0003%`** (worst single window `+0.1524%`, `max_kl = 0.067973`, `top1 >= 0.9964`). Free-greedy (`256` tokens, `4` windows): `3/4` matched `256/256` identically, `1/4` (`fineweb_edu_000`) diverged at step `216`.

---

## 4. Audited Discrepancies, Counter Bugs & Missing Evidence

### 4.1 Target Hash vs Lock Suite Hash Reconciled
Ledger `target_hash` differs from Lock v3 `combined_target_sha256` by construction, not data mismatch:
- `src/conversion/phase3_eval.zig:1206` hashes concatenated **raw `u32` target token bytes** across windows (`target_hash`).
- `src/conversion/phase6_lock.zig:1475` hashes concatenated **64-byte ASCII hex per-window `target_sha256` strings** (`combined_target_sha256`).
- Independent verification against on-disk `tokens.bin`, `role_masks.bin`, and `phase6_holdout_manifest.json` confirmed **100% match** for both hash definitions and for `combined_prompt_sha256`, `combined_window_sha256`, and `role_mask_sha256` across all 6 suites (`1k`–`128k`).

### 4.2 Cumulative `gpu_stats` Triangular Counter Bug & Masked Evictions
`MetalSession.reset()` (`src/metal/photon_runtime.zig:7708-7846`) omits `self.gpu_stats.reset()`, while `evalMultiWindowPhoton` (`src/conversion/phase3_eval.zig:1254-1264`) adds cumulative `sess.gpu_stats.*` after each window, weighting window $i$ by $(N - i)$ (total factor $T_N = N(N+1)/2$):

| Suite | `N` | $T_N = N(N+1)/2$ | Ledger `ckv_hits` | `ckv_hits / T_N` | Expected Full-K Hits/Win | Ratio & Finding |
|---|---:|---:|---:|---:|---:|---|
| `1k` | `42` | `903` | `243,727,360` | `269,908.48` | `269,568` | Exact baseline + `307,456` (`19,216 × 16` layers) from turn triggers on `4` chat windows |
| `4k` | `42` | `903` | `332,188,416` | **`367,872.00`** (exact) | `367,872` | `100.0%` exact (`16 × (496 + 192×32 + 511×32)`) |
| `16k` | `24` | `300` | `228,326,400` | **`761,088.00`** (exact) | `761,088` | `100.0%` exact |
| `32k` | `15` | `120` | `154,245,120` | **`1,285,376.00`** (exact) | `1,285,376` | `100.0%` exact |
| `64k` | `12` | `78` | `108,872,645` | `1,395,803.14` | `2,333,952` | **`59.8%` of full-K**, yet `ckv_misses = ckv_bg_demoted_misses = 0`! |
| `128k` | `9` | `45` | `72,855,239` | `1,619,005.31` | `4,431,104` | **`36.5%` of full-K**, yet `ckv_misses = ckv_bg_demoted_misses = 0`! |

- **Masked Evictions:** Metal counter 6 (`out_router_meta[6] += res_k` in `kernels/photon_ops.metal:7134`) records only selected resident hits; evicted blocks skipped in Stage 2 or excluded from selection are never counted in `ckv_misses` or `ckv_bg_demoted_misses`.
- **Biased `avg_bg_nodes`:** Because both `bg_chunks` and `bg_disp` suffer the same triangular sum, `avg_bg_nodes` is linearly weighted toward early windows.

### 4.3 128K `max_context = 131,072` vs `131,584` Scored Length Discrepancy
- Lock v3 binds `op.max_context = 131072`, and `src/conversion/phase4_pipeline.zig:701` rejects CLI `--max-context > 131072`.
- Yet `buildG2EvalPhotonConfig` (`phase4_pipeline.zig:1202`), `evalMultiWindowPhoton` (`phase3_eval.zig:1087`), and `evalMultiWindowNativeLoadedWithRecorder` (`phase3_eval.zig:871`) silently override runtime capacity upward to `@max(max_context_tokens, prompt_len + cont_len + 64)` = **`131,648`** to score the `131,584`-token (`131,072 + 512`) 128K windows.

### 4.4 Ledger Provenance Gaps, Inherited Tags & Missing Telemetry
- **Inherited Phase V gate tags:** All 16 PPL rows record `"gate":"P5-G7"`; RecGen row 17 records `"gate":"P5-G6"`.
- **Missing provenance fields:** Hard Needle rows (`10`–`11`) and Capability rows (`15`–`16`) omit `run_id`, `gate`, `utc`, `promotion_lock_sha256`, `build_git_sha`, `binary_sha256`, `role_masks_bin_sha256`, `manifest_sha`, `ckpt_manifest_sha`, and all memory telemetry. Capability candidate (`16`) omits `paired` and `native_pass_mask`. RecGen (`17`) omits `build_git_sha`, `binary_sha256`, and `role_masks_bin_sha256`.
- **Missing high-water memory telemetry in PPL ledger:** `MemoryTelemetryRecorder` was instantiated in `phase3_eval.zig`, but the PPL JSONL formatter in `phase4_pipeline.zig` emitted only post-drain `phys_bytes`, `tracked_bytes`, and `driver_bytes`—omitting `M_peak`, `M_prefill`, `M_steady`, `M_final`, `PeakBoundKind`, and thermal state.
- **Spec-vs-code mismatches:** `PHASE6_SPEC.md` §2.2 states Stage-1 `max` over sub-blocks and additive head-mean sticky recurrence, whereas `photon_router_p6.zig` and `kernels/photon_ops.metal` implement sub-block LSE and decayed-max / head-max sticky scores. `PHASE6_SPEC.md` §6.1 also cites `M = 64` for `hier_adaptive`, whereas the GPU emitter sets `bg_out_cap = bg_cap` (ignoring `bg_adaptive_top_m = 64`).
- **Comparator dispatch gap:** Conversion Native controls ran through `Qwen38MetalSession`'s generic split-K SDPA rather than `main`'s specialized GQA-6 / NAX exact dense path (`Qwen38HybridPhotonSession`), which Phase VII Gate G1 must benchmark directly under identical batch-1 no-drafter controls.
