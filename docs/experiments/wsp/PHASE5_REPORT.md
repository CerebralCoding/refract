# REFRACT — Analytical PHOTON Conversion, Phase V Report (`exp/wsp`)

- **Repository:** `https://github.com/CerebralCoding/refract`
- **Branch:** `exp/wsp`
  - Upstream `main`: `2f31cc4dcbdaa2f35dd21bd0b2cd59f738a9aba8`
  - Reviewed Phase IV head: `7aee098a3e0705a958d0bc69bd194b1a93f8d553` (`8` ahead / `0` behind `main`)
  - Frozen Phase V confirmation HEAD: `9d5c8d072f667158ac510cc5ba192cee0e69b4b1` (`32` ahead / `0` behind `main`, `24` Phase V commits; frozen binary `zig-out/bin/refract-convert-p5-final` SHA-256 `90202da6fbca59c86c59b9351403169953735821b74a48d062ecf0d761bdd5f5`)
  - Post-confirmation Interim Review remediations on `exp/wsp` (Findings 1–3): `b7c5f947e66995a84a4a8dd502f11c398a20e9fd` (strict vs boundary-exact mode separation & prefill sync profiler), `a0b52e9c37c14dd9ce865389f3aad92ba2a8d36a` (promotion lock `schema_version: 2`, 39 canonical fields), and `1982e4b9cc260413db057abc15827be3cf0ab2da` (`--profile-prefill` CLI forwarding & `CanonicalSpecJson` return type); `76/76` `AWSP-P5` CPU+GPU tests PASS, `ReleaseFast` clean.
- **Date:** 2026-12-16 / 2026-12-17
- **Hardware & OS:** `Mac17,14` Apple M5 Max (`18` CPU cores: `6` P / `12` E, `128 GiB` UMA), macOS `27.3` (Build `26C62`, SDK `27.3`), Native Zig `0.17.1` + Metal 4 (`Apple10`, `MTL4CommandQueue`, `MTLTensor`, `bfloat16`) + Apple Accelerate (`-Doptimize=ReleaseFast`).
- **Constraints:** Strictly gradient-free conversion and inference (zero backpropagation, PyTorch, or MLX); strictly 1-token-per-step decode (`load_drafter = false`, `load_mtp = false`, `max_verify_tokens = 1`); all Phase I–IV checkpoints and `phase2/3/4_ledger.jsonl` remain byte-immutable.
- **Frozen Checkpoints (Full-File / Manifest SHA-256):**
  - Native 27B Control (`qwen38-27b-p3-256k-hint8.rfrt`): `241408526471775de2623712fac47170254e2a317bd7b3c804d5efd5d7a10f46` / `3f8a849bd53392d0027a2f116ff6b3b037776a3139fe06118c1879fba47a5551`
  - Promoted Candidate (`exp-wsp-p4-qwen38-27b-fulldec1-div-256k-hint8pc.rfrt`): `c06c66ff0607b505f10a780135eda7dea528a8158fabc71fcdd6747fdcdc2ce5` / `aaf6e0bbddfe1a041709f25c61d6b15fa4d7ff63f766cad1c1c5faa9673c3f01`
- **Machine-Readable Artifacts:** [PHASE5_SPEC.md](PHASE5_SPEC.md), [phase5_control_manifest.json](phase5_control_manifest.json), [phase5_corpus_manifest.json](phase5_corpus_manifest.json) (`5d503dfb...`), [phase5_promotion_lock.json](phase5_promotion_lock.json) (file `67d10a95...`, canonical `a63d7831...`), [phase5_ledger.jsonl](phase5_ledger.jsonl) (`88` records: `64` dev/oracle + `24` sealed confirmation, SHA-256 `97f51658a69e8faba022d6ffc115f008a4fc592d8b8730531716cb81cb693f6b`).

---

## 1. Executive Summary & Honest Gate Verdicts (`P5-G0` – `P5-G7`)

Phase V diagnosed and resolved Phase IV's three primary failure modes on `Qwen3.8-27B` — **SWA-only prefill drift**, **stale decode routing + off-policy chat formatting**, and **`+10.95 GiB` resident weight duplication** — cutting unseen `4K` PPL delta from **`+17.14%` to `+0.10%`**, `16K` from **`+15.93%` to `+4.18%`**, `32K` from **`+25.08%` to `+6.51%`**, and `128K` from **`+27.26%` (dev) to `+3.12%` (sealed confirm)** while reducing `128K` isolated physical memory to **`30.71 GiB`** (**`-0.53 GiB` below Native `kv=i8`**) at **`3.21×` faster prefill** and **`2.59×` faster decode**.

At the same time, one-shot sealed confirmation (`G7-1`–`G7-7`) exposed **real, unmasked gate failures** under strict §9.3 statistical criteria: `16K` upper 95% CI (`+5.95% > +5%`), `32K` PPL (`+6.51% [3.90%, 9.53%]`), `128K` sample size (`n=4` underpowered), `100`-trial confirmation needles (`2K` `93%`, `4K` `92%`, `16K` `60%`), and a single-window `true_1k` `H=512` RecGen outlier (`3.926% > 3.0%`). All verdicts below are reported strictly without inflation.

| Gate | Objective | Verdict | Concise Ledger-Verified Outcome |
|---|---|---|---|
| **P5-G0** | Preflight, two-pass subspace solver, checked INT8 KV, v2 chat & lock scaffolding | **PASS** | Bit-exact (`0.000000` drift) reproduction of all 6 overlapping Phase IV baselines (`7aee098a`); 5-cycle lifecycle flat (`0.00 MiB` swap growth); `load_drafter=false` audited; v2 native chat (`<think>\n\n</think>\n\n`) cut Native 27B assistant-only PPL **509×** (`4826.03 -> 9.48`); `75/75` (`76/76` post-review) `AWSP-P5` tests PASS. |
| **P5-G1** | 2×2 factorial dense/sparse oracle & state fidelity | **PASS** | Exact additive decomposition (`id_res=0.00e0`) proved `delta_architecture` is negligible (`+0.06%` 1K, `-0.01%` 4K, `+0.28%` 16K), while **both** prefill (`+2.50%` 4K / `+8.68%` 16K) and decode (`+6.74%` 4K / `+13.27%` 16K) drive long-context loss; state fidelity proved 4.6× depth amplification and GDN norm shrinkage persisting through 512 dense decode steps. |
| **P5-G2** | Causal group frontier prefill (`HD`/`HS`, `>=75%` closure) | **PASS** | Closed **`93.03%`** of prefill NLL gap at `dev 4k` (`+2.50% -> +0.17%`) and **`87.99%`** at `dev 16k` (`+8.68% -> +1.01%`), cutting `seq=2048` logit KL **430×** (`0.2016 -> 0.00047`). *(Post-G7 Finding 1 separated strict `.causal_group_frontier` from `.causal_group_frontier_boundary_exact`.)* |
| **P5-G3** | Decode routing, bounded cache & dev needles | **PASS (dev PPL & cache); PARTIAL (strict needle CI)** | `router_refresh=1` + `W=512, K=32, M=64, Q=64` + `demote_to_bg_summary` (`fb=0`) + `stratified_coverage` drove `dev` PPL to **`+0.44%` (4K)**, **`+4.03%` (16K)**, **`+3.83%` (32K)**, **`+3.37%` (128K)**; `dev` needles hit `24/24` (2K), `24/24` (4K, `exact_kv` `24/24`, `summary_only` `0/24`), `22/24` (16K), though `AllReq` (`75.0%/79.2%/70.8%`) stayed below strict `80%`. |
| **P5-G4** | Tier 1 lossless weight & runtime memory ownership | **PASS** | SHA-256 layer aliasing (`-7.095 GiB`) + 0-ULP BF16 `dec_embed` (`-2.368 GiB`) + lower-encoder release (`-1.184 GiB`) + runtime right-sizing (`-0.247 GiB`) cut `full64` 128K physical RAM from `39.94 -> 30.49 GiB` (dev) / **`30.71 GiB` (sealed confirm, `-0.53 GiB` below Native `i8`)** with `0.000` quality delta. |
| **P5-G5** | Real-27B subspace proof (`G5.1`) & analytical recurrent surrogates (`G5.2`) | **PASS (`G5.1` + `G5.2` unit/analytical); DEFERRED (27B pruning deployment)** | `G5.1`: On real `Qwen3.8-27B` (`d_ff=17,408`), `subspace_supervised` (`r=1024`) ran **`29.8×` faster** on edit (`5.3s` vs `158.2s`), used **`3.11×` less peak RAM** (`2.52` vs `7.84 GiB`), and beat `primal_exact` val comm (`0.02236` vs `0.02255`). `G5.2`: All 3 surrogate families + closed-loop refit + 27B break-even accounting verified in `AWSP-P5`; unpruned `full64` retained since `d_arch <= +0.28%`. |
| **P5-G6** | Nested RecGen vs HierGen + free-greedy stability | **PASS (dev `1K/4K/16K` & confirm `4K/16K`); PARTIAL (confirm `true_1k` `H=512`)** | Passed all dev suites (`|RelPPL| <= 0.09%`, `KL <= 0.0013`) and sealed confirm `4k` (`H=64..1024`, `+0.120%`) and `16k` (`H=64..512`, `+0.058%`). Sealed `true_1k` passed `H=64/256` and achieved `4/4` bit-exact `256/256` free-greedy match, but failed `H=512` (`mean +0.106%, KL 0.00012`) on a single outlier window (`worst_w=3.926% > 3.0%`). `low_enc=0`, `rep_loop=false` everywhere. |
| **P5-G7** | One-shot fresh sealed confirmation & Pareto frontier | **PASS (`capability`, `legacy_1k`, `true_1k`, `4k`); FAIL (`16k` CI, `32k` PPL, `G7-5` needles); UNDERPOWERED (`128k` `n=4`)** | Fresh Schema v3 store (`148` windows, `0` P1–P4 overlap across `12.3M` shingles) + locked binary (`90202da6`). **PASS:** 240-task capability (`50.8%` vs `50.0%`, `+0.83 pp`, `0` regressions), `legacy_1k` (`-0.27%`), `true_1k` (`+0.03%`), `4k` (`+0.10%`, chat asst `-10.25%`). **FAIL:** `16k` (`+4.18%`, CI hi `+5.95% > 5%`), `32k` (`+6.51% [3.90, 9.53]`), 100-trial needles (`2K` `93%`, `4K` `92%`, `16K` `60%`). **128K:** `+3.12%` (`3.21×` prefill, `2.59×` decode, `-0.53 GiB` RAM vs Nat `i8`, `n=4` underpowered). |

---

## 2. Preflight, Core Repairs & Chat Sanity (`P5-G0`, `P5-G5.1`)

### 2.1 Before-Fix (`7aee098a`) Baseline Reproduction & Lifecycle (`P5-G0.1`)

Using pinned binary `zig-out/bin/refract-convert-p4-baseline` (`689c8452...`, `load_drafter=false`), every overlapping Phase IV perplexity baseline reproduced with **`0.000000` drift** and `0.00 MiB` swap growth (`vm.swapusage = 66.19M / 1024M` before and after):

| Suite (`target_hash[0..16]`) | Model | Reproduced PPL | Historical P4 PPL (Drift) | Prefill | Decode tok/s (`p95`) | `phys / drv GiB` |
|---|---|---:|---:|---:|---:|---:|
| `WT2 1K` (`3×` / `2×`) | Native HINT8 / `p3 dec56 OP-1` | `4.535476` / `4.699480` | `4.535476` / `4.699480` (`0.000000`) | `113.0` / `339.3ms` | `18.30` / `18.54` | `26.99` / `35.04` |
| `dev 1k` 12w (`419abb8c`) | Native `f32` / `i8` / `full64 OP-A` | `20.320` (`5.566` clean) / `20.097` / `19.309` (`5.622`) | `20.320176` (`0.000000`) | `0.09` / `0.09` / `0.36s` | `18.32` / `18.89` / `17.84` | `26.89` / `26.79` / `37.98` |
| `dev 4k` 4w (`04d7c7f5`) | Native `f32` / `i8` / `full64 OP-A` | `6.1727` / `6.1699` / `6.7297` (`+9.02%`) | `6.729697` (`0.000000`) | `3.37` / `3.16` / `12.82s` | `18.26` / `18.56` / `17.37` | `27.50` / `27.12` / `38.04` |
| `dev 16k` 4w (`a725bf94`) | Native `f32` / `i8` / `full64 OP-A` | `9.8828` / `9.8857` / `11.5876` (`+17.25%`) | exact (`0.000000` all 3) | `48.88` / `41.60` / `62.41s` | `14.64` / `15.33` / `17.06` | `28.84` / `27.39` / `38.53` |

Five-cycle `Qwen3.5-0.8B` PHOTON `dec23` lifecycle (`p5_g01_0.8b_dec23_lifecycle_5x`) held flat at `phys=2.51 GiB` (`trk=drv=2.22 GiB`, `low_enc=0`).

### 2.2 Real `Qwen3.8-27B` Two-Pass Subspace Solver Proof (`P5-G0.2` / `P5-G5.1`)

Apples-to-apples comparison on real `Qwen3.8-27B` (`d=5120, d_ff=17408`, pruning Layer 10 `absorb_prev_wdown`, `diverse_2048` + `dev_act_val_4096`, `phase5_ledger.jsonl` L63–64):

| Backend (`Qwen3.8-27B`, L10 pruned) | Rank | `MemoryPlan` (`gram / rhs / est`) | Edit L9 Wall | Total Wall | Live `peak_phys` | Final Val Comm (`cos`) | `\|\|dW\|\|/\|\|W0\|\|` | Jitter |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `primal_exact` | `17,408` | `6.77 / 4.65 / 14.77 GiB` | `158.2s` | `183.8s` | `7.84 GiB` | `0.02255` (`0.98870`) | `0.3554` | `0` |
| **`subspace_supervised`** | **`1,024`** | **`0.02 / 0.27 / 3.78 GiB`** (`338×` smaller Gram) | **`5.3s` (`29.8×`)** | **`33.0s` (`5.57×`)** | **`2.52 GiB` (`-5.32 GiB`)** | **`0.02236` (`0.98880`)** | **`0.2708`** | `0` |

### 2.3 Native Qwen3.8 v2 Chat Template Sanity (`P5-G0.4`)

Evaluated on Native 27B over 8 fresh dev OASST1 trees (`481` identical assistant target tokens, `excl_sep_pad=0`, `phase5_ledger.jsonl` L13–14):

| Format | Manifest SHA (`[0..16]`) | Assistant-Only NLL / **PPL** (`tok`) | Full-Transcript NLL / **PPL** (`tok`) | Reduction vs v1 |
|---|---|---:|---:|---|
| **v2 native (`<think>\n\n</think>\n\n`)** | `74e3577eab630571` | `2.248852` / **`9.4769`** (`481`) | `2.468050` / **`11.7994`** (`569`) | **509× asst / 276× full** (`-6.233 nats/tok`) |
| v1 legacy (missing `<think></think>`) | `fec641e718203197` | `8.481779` / `4826.0259` (`481`) | `8.090231` / `3262.4416` (`565`) | baseline (Phase IV off-policy bug) |

---

## 3. 2×2 Factorial Oracle & State Fidelity Diagnosis (`P5-G1`)

Executed on `p4_fulldec1_div_256k` (`OP-A`, `rec_gen`, `low_enc=0`, `id_res=0.00e0`, `phase5_ledger.jsonl` L15–20) against Native `f32`:

| Suite (`wins`, `targets`, `target_hash[0..16]`) | Native / `DD` / `SD` / `DS` / `SS` (nats/tok) | `d_arch` (95% CI) | `d_prefill` (95% CI) | `d_dec` (95% CI) | `d_int` (95% CI) | `total_delta` (95% CI) |
|---|---|---|---|---|---|---|
| `dev 1k` (`4w`, `4,096`, `a2d9bd8b`) | `2.2398` / `2.2404` / `2.2403` / `2.2487` / `2.2486` | **`+0.06%`** `[-0.06, +0.14]` | `-0.00%` `[-0.01, +0.01]` | `+0.84%` `[+0.31, +1.41]` | `-0.00%` | `+0.89%` `[+0.41, +1.49]` |
| `dev 4k` (`4w`, `4,096`, `04d7c7f5`) | `1.8201` / `1.8201` / `1.8448` / `1.8854` / `1.9007` | **`-0.01%`** `[-0.11, +0.07]` | **`+2.50%`** `[+1.35, +3.85]` | **`+6.74%`** `[+1.88, +14.62]` | `-0.92%` `[-2.34, +0.12]` | `+8.39%` `[+3.90, +16.32]` |
| `dev 16k` (`4w`, `2,048`, `a725bf94`) | `2.2908` / `2.2936` / `2.3768` / `2.4182` / `2.4588` | **`+0.28%`** `[+0.08, +0.48]` | **`+8.68%`** `[+5.18, +12.59]` | **`+13.27%`** `[+4.77, +27.18]` | `-4.17%` `[-7.84, -1.73]` | `+18.29%` `[+9.32, +32.50]` |

- **Causal Diagnosis:** (1) `delta_architecture` is near zero (`<= +0.28%`), proving unpruned `full64` RecGen needs no weight re-fit; (2) **both** prefill (`P5-G2`) and decode (`P5-G3`) are required at `4K` and `16K` (decode is `1.5×`–`2.7×` larger than prefill).
- **State Fidelity (`DD` vs `SD`, `dev 16k` window 0):** Drift jumps right past `W=128` (`seq=256`: `max_rel_l2 = 0.214`), amplifies `4.6×` across depth (`early_layer_rel_l2 = 0.0315 -> late = 0.1450`), starves GDN state norms (`L20 norm_ratio = 0.799`, `L62 = 0.840`), corrupts mid-deep full-attention K/V (`L43 v_rel_l2 = 0.864, v_cos = 0.642`), and **persists after 512 exact dense decode steps** (`L20/L41/L62 ssm_rel_l2 = 0.356/0.330/0.272`, `kl = 0.019`).

---

## 4. Causal Prefill (`P5-G2`), Decode Routing & Cache (`P5-G3`), and Tier 1 Memory (`P5-G4`)

### 4.1 Causal Group Frontier Prefill Closure (`P5-G2`)

Isolated `causal_group_frontier` (`Q=32`, Phase IV `W=128, K=16, M=32, r=16`) on `c00727d9` crushed the `>= 75%` prefill-closure gate at both `4K` and `16K` while `G4.2a` layer aliasing immediately cut resident memory by **`-7.07 GiB`** (`38.04 -> 30.97 GiB`, 0-ULP bit-exact `DD`):

| Suite (`4w`) | Native `f32` | `DD` (bit-exact) | G1 `SD` (SWA) | **G2 `HD` (`Q=32`)** | **Prefill Closure** | G1 `SS` | **G2 `HS` (`Q=32`)** | `HS` Δ vs Nat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev 4k` (`04d7c7f5`) | `1.82014` | `1.82009` | `1.84476` (`+2.50%`) | **`1.82181` (`+0.172%`)** | **`93.03%` (PASS)** | `1.90075` (`+8.39%`) | **`1.88113`** | `+6.29%` (beats `DS`!) |
| `dev 16k` (`a725bf94`) | `2.29080` | `2.29360` | `2.37682` (`+8.68%`) | **`2.30360` (`+1.005%`)** | **`87.99%` (PASS)** | `2.45876` (`+18.29%`) | **`2.39685`** | `+11.19%` (beats `DS`!) |

On `dev 4k` state fidelity (`DD` vs `HD`), `early_layer_rel_l2` dropped `4.0×` (`0.0337 -> 0.0084`), `late_layer_rel_l2` dropped `2.26×` (`0.1808 -> 0.0800`), `seq=2048` logit KL dropped **`430×`** (`0.2016 -> 0.00047`), and `12/12` probe positions matched argmax.

### 4.2 Controlled 27B Dev Decode, Cache & Tier 1 Memory Ablations (`P5-G3`, `P5-G4`)

The decisive `P5-G3` unlock was combining `causal_group_frontier` (`Q=64`) + `W=512, K=32, M=64` + **`--router-refresh 1`** (costing only `~0.8 ms/tok` under 100%-hit `compressed_kv_int8` while cutting `dev 16k` PPL delta by `-4.00 pp`) + `demote_to_bg_summary` (cutting `128K` stateless fallbacks to `fb=0` and runtime from `4+h -> 13.5m`) + Tier 1 weight/runtime optimizations (`-9.5` to `-10.9 GiB`):

| Dev Suite (`wins`, `target_hash`) | Config (`1024 MiB` INT8 KV, `fused_hint8`) | PPL | **Δ vs Native** | Prefill | Decode (`ord p95`) | `ckv` Hit (`fb`) | `phys / trk GiB` |
|---|---|---:|---:|---:|---:|---:|---:|
| `dev 16k` (4w, `a725bf94`) | Native `f32` / Native `i8` | `9.8828` / `9.8857` | `0.00%` / `+0.03%` | `48.9` / `41.6s` | `14.64` / `15.33` | — | `28.84` / `27.39` |
| `dev 16k` (4w) | P4 `OP-A` (`legacy_swa`, `W=128 K=16 M=32 r=16`) | `11.5876` | `+17.25%` | `62.41s` | `17.06` (`62.9ms`) | `100%` (`0`) | `38.53 / 38.24` |
| `dev 16k` (4w) | `B2.1` (`cgf Q=64`, `W=512 K=32 M=64 r=16`) | `10.6761` | `+8.03%` | `87.10s` | `15.41` (`69.3ms`) | `100%` (`0`) | `28.96 / 28.74` |
| `dev 16k` (4w) | `B2.4` (`OP-P5-HQ`: `W=512 K=64 M=64 r=1`) | **`10.1622`** | **`+2.83%`** | `93.67s` | `14.07` (`75.9ms`) | `100%` (`0`) | `29.02 / 28.80` |
| `dev 16k` (4w) | **`B2.5` (`OP-P5-Bal`: `W=512 K=32 M=64 r=1`)** | **`10.2811`** | **`+4.03%`** | `87.44s` | **`15.33`** (`69.7ms`) | `100%` (`0`) | **`28.96 / 28.74`** |
| `dev 16k` (4w) | `B2.6` (`OP-P5-Fast`: `W=256 K=32 M=64 r=1`) | `10.3115` | `+4.34%` | `83.95s` | **`15.87`** (`67.3ms`) | `100%` (`0`) | `28.93 / 28.70` |
| `dev 4k` (4w, `04d7c7f5`) | **`OP-P5-Bal`** vs Native `f32` (`6.1727`) | **`6.2002`** | **`+0.44%`** | `16.44s` | `15.59` (`68.5ms`) | `100%` (`0`) | `28.45 / 28.24` |
| `dev 32k` (4w, `eaf062ea`) | **`OP-P5-Bal` (`stratified`)** vs Native `i8` (`9.3727`) | **`9.7321`** | **`+3.83%`** | `186.38s` | **`15.29`** (`+22.0%` vs `12.53`) | `100%` (`0`) | `29.54 / 29.31` |
| `dev 128k` (1w, `9c4d34ee`) | P4 Native `i8` / P4 `OP-B` | `8.1096` / `10.3202` | `0%` / `+27.26%` | `2611s` / `552s` | `5.80` / `17.67` | — / `90% (fb=4)` | `30.96` / `39.94` |
| `dev 128k` (1w, `9c4d34ee`) | **`OP-P5-Bal` (`recency` / `stratified`, `rel_low_enc`)** | **`8.3795` / `8.3832`** | **`+3.33%` / `+3.37%`** | **`806.6` / `811.4s`** (`3.22×`) | **`15.12`** (`2.61×`, `70.4ms`) | `83.82%` / `83.88%` (`fb=0`) | **`30.49 / 29.07`** (`< Nat i8`) |

### 4.3 Dev Needle Retrieval (`P5-G3.3`, 24 Trials/Ctx, 8 Categories × 3 Distance Strata)

On `dev` (`phase5_ledger.jsonl` L50–57), `two_stage_rerank` (`25.0%` Ans, `RecBlk@K 20.0%`) and `quest_hybrid` (`70.8%` Ans, `RecBlk@K 30.3%`) underperformed `mean_key_q` (`79.2%` pre-fix) at `2K`. Adding exact final-token `T-1` multi-layer consensus routing (`e8c9b3d9`) lifted `dev` needles to **`70/72 (97.2%)`** across `2K/4K/16K` with zero INT8 quantization loss (`exact_kv == int8_cached == 24/24`) and zero summary leakage (`summary_only = 0/24`):

| Dev Context (`24t`, `OP-P5-Bal`) | Variant | `RecBlk@K` (95% CI) | `AllReq` | Exact `Ans` (Wilson 95%) | Paired `C - N` | Decode |
|---|---|---:|---:|---:|---:|---:|
| `2K` (`2048`, pre-`e8c9b3d`) | `int8_cached` (`mean_key_q`) | `54.1%` `[40.7, 67.5]` | `20.8%` | `19/24` (`79.2%`) | `-20.83 pp` | `15.91` |
| `2K` (`2048`, `e8c9b3d`) | `int8_cached` | **`92.8%`** `[87.2, 97.8]` | `75.0%` | **`24/24` (`100.0%`, `[86.2, 100]`)** | `0.00 pp` | `15.87` |
| `4K` (`3072`, `e8c9b3d`) | `int8_cached` / `exact_kv` (`fixed_trace`) | **`94.2%`** `[89.2, 98.6]` | `79.2%` | **`24/24` (`100.0%`)** / **`24/24`** | `0.00 pp` | `15.68` / `16.31` |
| `4K` (`3072`, negative ctrl) | `summary_only` (`K=0`) | `0.0%` | `0.0%` | **`0/24` (`0.0%`)** | `-100.00 pp` | `17.98` |
| `16K` (`15360`, `e8c9b3d`) | `int8_cached` | **`91.9%`** `[86.4, 96.9]` | `70.8%` | **`22/24` (`91.7%`, `[74.2, 97.7]`)** | `-8.33 pp` `[-20.8, 0.0]` | `15.49` |

---

## 5. Analytical Recurrent Surrogates (`P5-G5.2`) & Dev RecGen Stability (`P5-G6`)

- **State-Aware Analytical Recurrent Surrogates (`P5-G5.2`, [phase5_surrogate.zig](../../../src/conversion/phase5_surrogate.zig)):** Implemented all three strictly gradient-free surrogate families (`LinearStateSurrogate` with exact `dgeev_` spectral-radius + finite-horizon `dgesvd_` operator-norm stability checks & SVD projection, unconditionally contractive `DecayBankSurrogate`, and `CompactGdnShadow` delta-rule matrix surrogate for $r_k, r_v \in \{16, 32, 64, 128\}$), closed-loop alternating forward-only rollout refit (`<= 3` passes, zero BPTT, `4×` trust-region damping), and honest 27B break-even resource accounting vs 1 deleted GDN layer (`383.67 MiB` weights, `3.0 MiB` FP32 state). All surrogate unit/stability/break-even tests pass (`AWSP-P5`); because `P5-G1` proved unpruned `full64` has `delta_architecture <= +0.28%`, depth-pruned surrogate deployment was deferred rather than risking quality regressions.
- **Dev Nested RecGen vs HierGen + Free-Greedy Stability (`P5-G6`, `OP-P5-Bal`, `phase5_ledger.jsonl` L60–62):** **100% PASS** across all three dev suites (`first_target max_abs_logit_diff = 0.000000`, `non_finite_count = 0`, `nested_prefix_verified = true`, `rep_loop = false` on 10/10 free-greedy windows, `lower_enc_disp = 0`):
  - `dev 1k` (6w, `p=64, H=64..1024`): `H=1024 RelPPL = -0.043% [-0.066, -0.017]`, `worst_w = 0.009%` (max `0.204%` @ `H=64`), `KL = 0.00006`, `top1 = 99.74%`; Free-Greedy `256, 58, 256, 256` (`18.44–18.47 tok/s`).
  - `dev 4k` (6w, `p=3072, H=64..1024`): `H=1024 RelPPL = +0.085% [-0.059, +0.243]`, `worst_w = 0.397%`, `KL = 0.00133`, `top1 = 99.27%`; Free-Greedy `256, 121, 190, 119` (`15.74–15.81 tok/s`).
  - `dev 16k` (4w, `p=15360, H=64..512`): `H=512 RelPPL = -0.085% [-0.147, -0.022]`, `worst_w = 0.005%` (max `0.413%` @ `H=64`), `KL = 0.00027`, `top1 = 99.22%`; Free-Greedy `128, 128` (`2/2` exact, `15.56–15.59 tok/s`).

---

## 6. One-Shot Fresh Sealed Confirmation (`P5-G7`) & Pareto Analysis

All 24 sealed confirmation runs (`phase5_ledger.jsonl` L65–88) executed once on frozen binary `refract-convert-p5-final` (`90202da6...`, commit `9d5c8d07`) bound to canonical promotion lock `phase5_promotion_lock.json` (`67d10a95...`, canonical `a63d7831...`) and fresh Schema v3 read-only (`0444`) confirmation store `zig-out/phase5-confirm/` (`148` windows across 6 suites; `0` shared doc IDs, group keys, norm hashes, or 13-token shingles against all `24,767` prior P1–P4 documents / `12,297,182` shingles). Every single run verified `load_drafter = false`, `lower_enc_disp = 0`, and `ckv_fallback_blocks = 0`.

### 6.1 G7-1: 240-Task Deterministic Paired Capability Suite (`p5_g7_confirm:capability_240`) — **PASS**

| Category (`n`) | Native 27B | `OP-P5-Bal` (Wilson 95% CI) | Paired `C - N` (95% CI) | Discordant (`C-only / N-only`) | Gate |
|---|---:|---:|---:|---:|---|
| `math` (`60`) | `0.0%` (`0/60`) | `1.7%` (`1/60`, `[0.3, 8.9]`) | `+1.67 pp` `[0.00, +5.00]` | `1 / 0` | **PASS** |
| `instruction_following` (`60`) | `83.3%` (`50/60`) | `83.3%` (`50/60`, `[72.0, 90.7]`) | `0.00 pp` `[0.00, 0.00]` | `0 / 0` | **PASS** |
| `code_reasoning` (`60`) | `16.7%` (`10/60`) | `18.3%` (`11/60`, `[10.6, 29.9]`) | `+1.67 pp` `[0.00, +5.00]` | `1 / 0` | **PASS** |
| `grounded_qa` (`60`) | `100.0%` (`60/60`) | `100.0%` (`60/60`, `[94.0, 100.0]`) | `0.00 pp` `[0.00, 0.00]` | `0 / 0` | **PASS** |
| **Aggregate (`240`)** | **`50.0%` (`120/240`)** | **`50.8%` (`122/240`, `[44.5, 57.1]`)** | **`+0.83 pp` `[0.00, +2.08]`** (`1s-lo 0.00`) | **`2 / 0` (ZERO regressions)** | **PASS** |

### 6.2 G7-2, G7-3, G7-4, G7-7: Complete Fresh Sealed Perplexity, Dual-Masked Chat & Efficiency

*Memory note:* Paired `g2_eval` runs (`legacy_1k`–`32k`) hold both Native `f32` and `OP-P5-Bal` in one process (`phys` ~`54.8–56.0 GiB` combined high-water); table reports standalone `phys GiB` for isolated runs (`Native f32`, `Native i8`, and `OP-P5-Bal 128k`) and `OP-P5-Bal` live `tracked GiB` for paired runs (`+~0.3 GiB` vs isolated `phys` as verified on `dev` §4.2 and isolated `128k`).

| Suite (`wins`, `targets`, `tgt[0..8]`) | Model | PPL (Worst) | **Δ vs Nat `f32` (95% CI)** | Prefill | Decode (`ord p95`) | `ckv` Hit (`demote`) | Memory (`phys` / `trk` GiB) | Strict Quality Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`legacy_1k`** (`36w`, `36,864`, `eab90cbb`) | Nat `f32` / Nat `i8` | `5.2550` / `5.2535` | `0%` / `-0.03%` | `0.088` / `0.088s` | `18.50` / `19.07` | — | `27.11` / `27.07` phys | Reference |
| **`legacy_1k`** (`36w`) | **`OP-P5-Bal`** | **`5.2410`** (`48.78`) | **`-0.27%` `[-0.99, +0.23]`** | `0.474s` | `17.37` (`63.8ms`) | `100%` (`0`) | `26.88` trk (paired) | **PASS** |
| **`true_1k`** (`36w`, `18,432`, `2fb34e1a`) | Nat `f32` / Nat `i8` | `4.9757` / `4.9479` | `0%` / `-0.56%` | `0.802` / `0.782s` | `18.47` / `19.11` | — | `27.41` / `27.32` phys | Reference |
| **`true_1k`** (`36w`) | **`OP-P5-Bal`** | **`4.9774`** (`50.10`) | **`+0.03%` `[-0.72, +0.53]`** | `5.230s` | `16.08` (`65.9ms`) | `100%` (`0`) | `26.88` trk (paired) | **PASS** |
| **`4k`** (`36w`, `36,836`, `a815416b`) | Nat `f32` / Nat `i8` | `4.9980` / `5.0006` | `0%` / `+0.05%` | `3.371` / `3.158s` | `18.40` / `18.75` | — | `27.72` / `27.40` phys | Reference |
| **`4k`** (`36w`, `excl_sep=28`) | **`OP-P5-Bal`** | **`5.0033`** (`25.34`) | **`+0.10%` `[-4.62, +3.41]`** | `16.487s` | `15.76` (`67.0ms`) | `100%` (`0`) | `27.05` trk (paired) | **PASS** |
| **`16k`** (`24w`, `12,288`, `50dc46f3`) | Nat `f32` / Nat `i8` | `3.0708` / `3.0710` | `0%` / `+0.01%` | `48.84` / `41.46s` | `14.81` / `15.55` | — | `29.07` / `27.68` phys | Reference |
| **`16k`** (`24w`) | **`OP-P5-Bal`** | **`3.1991`** (`23.87`) | **`+4.18%` `[+2.70, +5.95]`** | `86.99s` | **`15.49`** (`+4.6%` vs `f32`) | `100%` (`0`) | `27.55` trk (paired) | **FAIL** (CI hi `5.95% > 5%`) |
| **`32k`** (`12w`, `6,144`, `8680b439`) | Nat `f32` / Nat `i8` | `3.3096` / `3.3103` | `0%` / `+0.02%` | `191.37` / `160.21s` | `11.48` / `12.54` | — | `31.06` / `28.18` phys | Reference |
| **`32k`** (`12w`) | **`OP-P5-Bal`** | **`3.5252`** (`10.54`) | **`+6.51%` `[+3.90, +9.53]`** | **`185.21s`** (`-3.2%` vs `f32`) | **`15.27`** (**`+33.0%` / `+21.8%`**) | `100%` (`0`) | `28.12` trk (paired) | **FAIL** (`> 5%`) |
| **`128k`** (`4w`, `1,024`, `f774abfc`) | Nat `i8` (isolated) | `1.0865` (`1.29`) | `0.00%` (vs `i8`) | `2611.04s` | `5.81` (`173.3ms`) | — | `31.24 / 30.75` | Reference |
| **`128k`** (`4w`, isolated) | **`OP-P5-Bal`** | **`1.1204`** (`1.37`) | **`+3.12%`** (vs `i8`, `n=4`) | **`813.91s` (`3.21×`)** | **`15.04` (`2.59×`, `70.9ms`)** | `82.6%` (`1.82M, fb=0`) | **`30.71 / 29.07`** (`-0.53 GiB`) | **UNDERPOWERED** (`n=4 < 8`; pt `<=5%`) |

- **Dual-Masked Chat Results (`Native f32 / Native i8 / OP-P5-Bal`):**
  - `legacy_1k` (`5,818` asst / `6,144` full): Assistant-only **`3.054 / 3.048 / 2.992`** (`-2.01%`); Full-transcript `3.960 / 3.953 / 3.853`.
  - `true_1k` (`3,042` asst / `3,072` full): Assistant-only **`3.478 / 3.364 / 3.414`** (`-1.84%`); Full-transcript `3.513 / 3.399 / 3.452`.
  - `4k` (`5,084` asst / `6,116` full, `excl_sep_pad=28`): Assistant-only **`5.560 / 5.586 / 4.990`** (`-10.25%`); Full-transcript `10.323 / 10.354 / 9.720`.
- **Per-Domain PPL (`Native f32 / OP-P5-Bal`):**
  - `legacy_1k`: `fw 6.899/6.906`, `dolma 6.487/6.505`, `code 1.699/1.703`, `math 3.361/3.367`, `chat 3.960/3.853`, `multi 20.808/20.887`.
  - `true_1k`: `fw 5.105/5.125`, `dolma 9.250/9.268`, `code 1.533/1.535`, `math 3.006/3.019`, `chat 3.513/3.452`, `multi 19.847/20.015`.
  - `4k`: `fw 5.500/5.561 (+1.11%)`, `dolma 7.628/7.721 (+1.22%)`, `code 1.531/1.545 (+0.91%)`, `math 2.976/3.032 (+1.88%)`, `chat 10.322/9.720 (-5.83%)`, `multi 7.927/8.051 (+1.56%)`.
  - `16k`: `dolma 7.195/7.502 (+4.27%)`, `code 1.194/1.244 (+4.19%)`, `multi 3.637/3.753 (+3.19%)`.
  - `32k`: `dolma 7.117/7.648 (+7.46%)`, `code 1.264/1.338 (+5.85%)`, `multi 4.124/4.285 (+3.90%)`.
  - `128k` (per-window NLL `Nat i8 / OP-P5-Bal`): `w0 0.0011/0.0023 (+0.12%)`, `w1 0.0749/0.1370 (+6.42%)`, `w2 0.2558/0.3126 (+5.85%)`, `w3 0.0000/0.0027 (+0.27%)`.

### 6.3 G7-5: Fresh Confirmation Needle Retrieval (`100` Trials/Ctx, Sealed Haystack) — **FAIL**

All 3 contexts ran with `100.0%` INT8 KV hit rate (`ckv_misses=0, evictions=0, low_enc=0`), isolating the `16K` drop cleanly to **routing recall (`RecBlk@K`)** under the harder unseen sealed haystack (`phase5_ledger.jsonl` L81–83):

| Context (`100t`, `prompt_sha[0..8]`) | Native Ans (Wilson 95%) | **`OP-P5-Bal` Ans (Wilson 95%)** | `RecBlk@K` (95% CI) | `AllReq` | Paired `C - N` (95% CI, `1s-lo`) | Discordant (`C / N`) | §9.3 Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `2K` (`p=2048`, `2bf4149e`) | `99.0%` `[94.6, 99.8]` | **`93.0%`** `[86.3, 96.6]` | `95.5%` `[92.7, 98.0]` | `85.0%` | `-6.00 pp` `[-13.1, -1.0]`, lo `-12.0` | `0 / 6` | **FAIL** (`1s-lo < -10pp`) |
| `4K` (`p=3072`, `6f653a6c`) | `100.0%` `[96.3, 100]` | **`92.0%`** `[85.0, 95.9]` | `91.1%` `[88.7, 93.5]` | `65.0%` | `-8.00 pp` `[-16.2, -2.0]`, lo `-14.6` | `0 / 8` | **FAIL** (`AllReq < 80%`, `lo < -10`) |
| `16K` (`p=15360`, `83de9313`) | `99.0%` `[94.6, 99.8]` | **`60.0%`** `[50.2, 69.1]` | `79.9%` `[76.2, 83.6]` | `32.0%` | `-39.00 pp` `[-50.0, -27.7]`, lo `-48.5` | `1 / 40` | **FAIL** (all needle gates) |

- **Failure diagnosis:** At `2K`/`4K`, `multilingual` (`58.3%` / `66.7%` vs `91.7%` / `100%`) accounted for over half of all misses (`4/6` at 2K, `4/8` at 4K). At `16K`, `RecBlk@K` fell from `91.9%` (dev 24t) to `79.9%` (confirm 100t) and `AllReq` from `70.8%` to `32.0%` across all strata (`near 70.6%`, `mid 54.6%`, `far 54.6%`), hitting `multilingual` (`25.0%`), `single_needle` (`38.5%`), `multi_needle` (`46.2%`), and `code_symbol` (`58.3%`) hardest (`paraphrase 91.7%`, `distractors 84.6%`). Because `ckv_hit_rate == 1.000`, `mean_key_q` mean-pooling dilution over 928 blocks — not INT8 KV or cache eviction — is the primary bottleneck.

### 6.4 G7-6: Fresh Confirmation Nested RecGen vs HierGen + Free-Greedy Stability (`phase5_ledger.jsonl` L84–86)

All 3 confirmation suites recorded `first_target max_abs_logit_diff = 0.000000`, `non_finite_count = 0`, `nested_prefix_verified = true`, `lower_enc_disp = 0`, and `rep_loop = false` on `12/12` free-greedy windows:

| Suite (`wins`, `p`) | Horizon `H` | `RelPPL` (95% CI) | Worst Win | Mean `KL` (`p95`) | `top1` | Gate | Free-Greedy (`matched_pfx`, `rec tok/s`) |
|---|---:|---:|---:|---:|---:|---|---|
| `true_1k` (`36w`, `1024`) | `64` / `256` | `+0.061%` / `+0.062%` | `0.95%` / `2.19%` | `0.00009` / `0.00009` | `99.87%` / `99.73%` | **PASS** | **`4/4` exact `256/256`** (`first_div=null`), `16.00–16.14` |
| `true_1k` (`36w`, `1024`) | `512` | `+0.106%` `[-0.019, +0.337]` | **`3.926%` (`>3%`)** | `0.00012` (`0.00026`) | `99.75%` | **FAIL** (1 outlier) | `pre_div_mean_kl 0.00001–0.00006` |
| **`4k`** (`36w`, `3072`) | `64/256/512/1024` | `-0.041 / +0.038 / +0.137 / +0.120%` | max `2.414%` | `0.00068` (`0.00104`) | `99.57%` | **OVERALL PASS** | `256, 256, 256, 198` of `256`, `15.71–15.79` |
| **`16k`** (`24w`, `15360`) | `64/256/512` | `-0.092 / -0.014 / +0.058%` | max `0.598%` | `0.00160` (`0.00223`) | `99.47%` | **OVERALL PASS** | `56, 90, 128(null), 68` of `128`, `15.42–15.51` |

### 6.5 Four-Axis Pareto Frontier & Honest Dominance Classification (§9.4)

Evaluating `(prefill_s, decode_s_per_tok, peak_phys_gib, quality_loss_nats)` against Native `f32` (`<=16K`) and tuned Native `i8` (`32K`/`128K`):
- **`1K` (`legacy_1k`, `true_1k`) & `4K`:** Quality **PASS** (`-0.27%`, `+0.03%`, `+0.10%` PPL; capability `+0.83 pp`), but Native is faster on prefill (`0.09–3.37s` vs `0.47–16.49s`) and decode (`18.4–19.1` vs `15.8–17.4 tok/s`) at similar memory -> **`tradeoff_quality_vs_speed` / dominated on speed** at short context.
- **`16K`:** Beats Native `f32` decode (`15.49` vs `14.81 tok/s`, `+4.6%`), matches Native `i8` decode (`15.55 tok/s`), slower prefill (`87.0s` vs `48.8/41.5s`), and **fails strict quality/needle CI** (`+4.18%` CI hi `+5.95%`, needles `60%`) -> **NO Pareto win claimed (`tradeoff_multi_axis`, quality gate FAIL)**.
- **`32K`:** Beats Native `f32` prefill (`185.2s` vs `191.4s`, `-3.2%`) and beats both Native `f32` (`+33.0%`) and `i8` (`+21.8%`) on decode (`15.27` vs `11.48 / 12.54 tok/s`), but **fails `+5%` PPL gate** (`+6.51%`) -> **`tradeoff_quality_vs_speed` (quality gate FAIL)**.
- **`128K`:** Beats tuned Native `i8` on **all three efficiency axes simultaneously** — **`3.21×` faster prefill** (`813.9s` vs `2611.0s`), **`2.59×` faster decode** (`15.04` vs `5.81 tok/s`), and **`-0.53 GiB` lower isolated physical RAM** (`30.71` vs `31.24 GiB`; `-1.67 GiB` tracked) — with `+3.12%` PPL (`<= +5%` point estimate, explicitly flagged **underpowered** at `n=4 < 8` contiguous code windows) -> **`tradeoff_quality_vs_speed_and_memory` (promising efficiency crossover, not formal CI-powered non-inferiority)**.

---

## 7. Interim Review Remediation & Audit (Findings 1–3)

During post-freeze interim review, three engineering findings were audited and remediated on `exp/wsp` (`b7c5f947`, `a0b52e9c`, `1982e4b9`; `76/76` `AWSP-P5` CPU+GPU tests PASS, `ReleaseFast` clean) without altering immutable sealed confirmation artifacts (`phase5_promotion_lock.json`, `phase5_ledger.jsonl`).

### 7.1 Finding 1 — Final-Token Routing & Chunk Equivalence (`e8c9b3d9`)

- **Issue:** Commit `e8c9b3d9` inserted 1-token exact-query `T-1` routing + multi-layer consensus inside `Phase5PrefillMode.causal_group_frontier`, making the final prompt token `T-1` boundary-dependent and relaxing multi-turn `appendTokens` equivalence tests.
- **Remediation (`b7c5f947`, `src/generation/session.zig`, `src/metal/photon_runtime.zig`, `tests/phase5_prefill_g2_test.zig`, `tests/phase5_g3_runtime_test.zig`):**
  1. **Strict `.causal_group_frontier`:** Restored strict absolute-position group-start routing (`group_idx = t / Q`, anchored at `g * Q`) over **every** prompt token `[0..T)` including `T-1` (zero prompt-boundary special-casing, `track_consensus` disabled unless `exact_token_route`). Restored strict prefix invariance over ALL `[0..prefix_len)` and strict multi-turn `appendTokens` parity (`< 3e-4`, `rel_l2 < 3e-4`).
  2. **Explicit `.causal_group_frontier_boundary_exact`:** Separated `e8c9b3d9`'s exact `q_{T-1}` multi-layer consensus routing into a distinct opt-in enum/CLI mode (`"causal_group_frontier_boundary_exact"`, `usesBoundaryExactFinalToken()`), tested against its own acceptance criteria (prefix invariance over `[0..prefix_len - 1)`, monolithic == chunked parity, and explicit delta verification vs strict `.causal_group_frontier`).
- **Sealed G7 Disclosure:** All sealed G7-1..G7-7 confirmation runs on `9d5c8d07` executed `e8c9b3d9`'s boundary-exact `T-1` behavior (now explicitly named `causal_group_frontier_boundary_exact`).
- **27B Dev Comparison — Strict vs Boundary-Exact (`commit 1982e4b9`, `zig-out/p5_review_diag_ledger.jsonl` L5–8, dev manifest `9e625b89`, `OP-P5-Bal`, 4w each):**

| Dev Suite (`target_hash[0..8]`) | Prefill Mode | PPL (`worst_w`) | Δ PPL (`bexact vs strict`) | Uncontended Prefill ms | Syncs (`enc_roll / route_rb / other`) | GPU Util % | `ckv` Hits (`low_enc`) |
|---|---|---:|---:|---:|---|---:|---|
| `4k` (`T=3072`, `04d7c7f5`, 4,096t) | `causal_group_frontier` (strict) | `6.200159` (`11.8946`) | baseline | `16,351.0` | `866` (`1 / 624 / 241`) | `98.5%` | `270,892` (`0`, 100%) |
| `4k` (`T=3072`, `04d7c7f5`, 4,096t) | `causal_group_frontier_boundary_exact` | `6.201615` (`11.8947`) | **`+0.023%`** (`+0.001456`) | `16,546.3` (`+1.19%`) | `883` (`1 / 640 / 242`, **`+17`**) | `98.1%` | `275,702` (`0`, 100%) |
| `16k` (`T=15360`, `a725bf94`, 2,048t) | `causal_group_frontier` (strict) | `10.282604` (`14.6320`) | baseline | `86,934.7` (wins 1–3 `86.7–87.0s`) | `5,283` (`3 / 3,696 / 1,584`) | `98.2%` | `1,214,481` (`0`, 100%) |
| `16k` (`T=15360`, `a725bf94`, 2,048t) | `causal_group_frontier_boundary_exact` | `10.271081` (`14.6242`) | **`-0.112%`** (`-0.011523`) | `87,230.6` (win 0, `+0.34%`)* | `5,300` (`3 / 3,712 / 1,585`, **`+17`**) | `98.1%–98.6%` | `1,219,529` (`0`, 100%) |

  *\*Note: On `p5_diag_f1_16k_4w_bexact`, window 0 matched the isolated 1-window `16k` profile (`87,230.6ms` vs `87,294.7ms`), while windows 1–3 experienced host background/power throttling (`132–142s`, ledger median `132,292.6ms`, `dec 10.95 tok/s`, still `98.4%–98.6%` GPU utilization); PPL and sync counts are deterministic. Per-window NLLs (`4k` strict `[1.0493, 1.3621, 2.4761, 2.4109]` vs bexact `[1.0492, 1.3637, 2.4761, 2.4102]`; `16k` strict `[2.6832, 2.5912, 2.0475, 1.9999]` vs bexact `[2.6827, 2.5897, 2.0450, 2.0000]`) confirm negligible language-modeling delta (`+0.023%` at 4K, `-0.112%` at 16K) and the exact `+17` sync delta (`+16 route_rb`, `+1 other`) predicted by static audit. Strict `.causal_group_frontier` therefore preserves `[0..prefix_len)` prefix invariance and `< 3e-4` multi-turn `appendTokens` parity with essentially identical 27B perplexity.*

### 7.2 Finding 2 — Prefill Synchronization Overhead Audit & Profiler (`b7c5f947`)

- **Static Sync Count Audit (`src/metal/photon_runtime.zig`):**
  - **Monolithic `prefill()` -> `prefillCore()` (used by ALL G7 / `phase3_eval` harnesses):** Executes **ZERO** per-`C1=4` encoder rollover syncs (`ENC_PREFILL_CHUNK_ROWS = 2048` batched at L12997 -> `18` syncs at 128K; `dec[L-1..1]` batched at stride `512` at L13438 -> `15` syncs; `1` barrier at L13467; `1` final CB at L14065). However, total GPU syncs at `128K` (`Q=64, W=512, B=16, L_full=16`, `OP-P5-Bal` with `stratified_coverage`) reach **`42,916 + N_promotions`**, dominated by:
    1. Per-layer CPU routing readbacks (`"p5_g2_layer_route"`, L10399): $N_{\mathrm{elig},g} \cdot L_{\mathrm{full}} = 2{,}040 \times 16 = \mathbf{32{,}640}$ syncs (strict: `32,624`; P5 extrema `"p5_g3_group_q_readback"` L10294: $N_g \cdot L_{\mathrm{full}} = 32{,}784$).
    2. Per-block `p5_cache_dir` quantize/promote syncs (active whenever `p5_cache_policy != .recency_ring`, L10906–10907 -> L7194/L7090): $\lfloor T/B \rfloor + N_{\mathrm{promotions}} = \mathbf{8{,}192 + N_{\mathrm{promotions}}}$ syncs.
    3. Per-microgroup `dec[0]` completion (`"p5_g2_causal_group"`, L10894): $N_g = \mathbf{2{,}049}$ syncs.
  - **Chunked/streamed `stepPrefillChunk()` / `appendTokens()` -> `ingestCausalHierSpan()`:** Fires 1 `"p5_g2_enc_roll_sync"` (`commitAndWait`, L11096) every `C1=4` tokens (**`32,768` rollover syncs at 128K**), bringing chunked 128K total to `~75,650+` syncs.
- **Profiler Instrumentation (`PrefillProfileCounters`, `--profile-prefill`):** Zero-math-change counters on `MetalSession` (`command_buffers_submitted`, `gpu_sync_waits`, `encoder_rollover_syncs`, `routing_readback_syncs`, `other_syncs`, `total_prefill_ns`, `gpu_wait_ns`, `gpu_kernel_ns`, `cpu_routing_ns`, `encoder_rollover_ns`), wired through `phase3_eval.zig` and `cli.zig`.
- **Measured 27B Dev Prefill Profile (`4K / 16K / 32K / 128K`, `commit 1982e4b9`, `--profile-prefill`, `OP-P5-Bal` `causal_group_frontier_boundary_exact`, 1w dev each, `zig-out/p5_review_diag_ledger.jsonl` L1–4):**

| Dev Suite (`T`, win 0) | `total_ms` | `gpu_wait_ms` | `gpu_kernel_ms` | **GPU Util %** | **Host+Sync Overhead %** | `cpu_route_ms` | `enc_roll_ms` | `cbs` = `syncs` | `enc_roll` | `route_rb` | `other` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4k` (`T=3072`) | `16,845.49` | `16,788.09` | `16,251.82` | **`96.5%`** *(steady `98.1%`)* | **`3.5%`** (`0.59s`) | `3.74` (`0.02%`) | `1,430.09` | `883` | `1` | `640` | `242` |
| `16k` (`T=15360`) | `87,294.31` | `86,890.74` | `85,609.34` | **`98.1%`** | **`1.9%`** (`1.68s`) | `118.19` (`0.14%`) | `5,984.73` | `5,300` | `3` | `3,712` | `1,585` |
| `32k` (`T=31744`) | `184,227.34` | `183,105.26` | `180,653.84` | **`98.1%`** | **`1.9%`** (`3.57s`) | `479.54` (`0.26%`) | `12,772.85` | `11,273` | `7` | `7,808` | `3,458` |
| `128k` (`T=130816`) | `801,348.60` | `791,636.90` | `782,205.95` | **`97.6%`** | **`2.4%`** (`19.14s`) | `6,974.56` (`0.87%`) | `74,158.06` | `50,000` | `34` | `32,576` | `17,390` |

- **Finding 2 Verdict:** **NO synchronization bottleneck on the monolithic G7 `prefill()` path.** Live profiling confirms the static audit to the exact count: zero per-`C1=4` rollover syncs (`enc_roll = 34` at 128K, not `32,768`), and GPU kernel execution accounts for **`96.5%–98.1%`** of wall time across `4K–128K`. Even at `128K` across `50,000` syncs (`32,576` `route_rb` + `17,390` `other` = `2,045` group CBs + `8,176` cache quantizes + `7,168` promotions + `1` final CB), total host+sync overhead is only **`19.14s` (`2.39%` of `801.35s`)** — comprising `6.97s` (`0.87%`) CPU routing, `9.43s` (`1.18%`, `~189 µs/sync`) Metal CB wait overhead, and `2.74s` (`0.34%`) other host time — far below the `15–20%` intervention threshold. No monolithic-prefill rewrite is justified by sync overhead; if pursued in Phase VI, optimization effort belongs on streamed/chunked `ingestCausalHierSpan()` (`floor(T/C1)` rollover syncs) rather than monolithic `prefill()`.

### 7.3 Finding 3 — Promotion Lock Audit & `schema_version: 2` Remediation (`#197`, `a0b52e9c`)

Independent read-only audit (`#197`) compared all 28 fields bound in `schema_version: 1` (`phase5_promotion_lock.json`, `a63d7831...`) against every effective runtime parameter in `SessionConfig` (`src/generation/session.zig:353-456`), `PhotonEvalConfig` (`src/conversion/phase3_eval.zig:880-918`), and `CliOptions` (`src/conversion/cli.zig:179-250`):

| Omitted v1 Knob | Code Default (`9d5c8d07`) | Active in Sealed G7? | Reconstructed Status & Citations |
|---|---:|---|---|
| `p5_pin_sink_blocks` | `1` (`cli.zig:240`, `session.zig:422`) | **YES** | Constant `1` across all G7 runs (`photon_runtime.zig:5989, 10338, 10843`). |
| `include_assistant_eos` | `false` (`cli.zig:223`, `phase4_pipeline.zig:134`) | **YES** (`g2_eval` chat) | Constant `false`, corroborated by exact matched `chat_assistant_only_tokens` (`5818`/`3042`/`5084`) across Native & `OP-P5-Bal`. |
| `native_prefill_chunk` | `0` (`cli.zig:210`) | **YES** (Native) | Logged as `pref_chunk: 0` in all 15/15 Native `g2_eval` ledger records. |
| `p5_adaptive_k_min`, `p5_adaptive_k_max`, `p5_adaptive_mass_thresh`, `p5_max_visited_nodes`, `p5_max_bg_nodes`, `p5_query_pool_len` | `0`, `0`, `0.0`, `256`, `64`, `8` | **NO (DEAD CODE)** | Strictly guarded by `p5_router_mode.isExtrema()` (`photon_runtime.zig:5614-5622, 5875, 7182-7197`); locked `p5_router_mode = "legacy"`. |
| `router_hybrid_alpha` | `0.5` (`cli.zig:179`) | **NO (DEAD CODE)** | Only read under `router_mode == .quest_hybrid` (`8731, 9174, 10304`); locked `"mean_key_q"`. |
| `phase5_oracle_mode` | `.none` (`session.zig:411`) | **NO (HARDCODED `.none`)** | Unreachable in G2/G3/G6/G7 harnesses (`phase3_eval.zig:934`, `phase5_retrieval.zig:1718`, `phase5_recgen.zig:1613`, `phase5_capability.zig:2244`). |

- **Audit Integrity Verdict (`#197`): PASS — NO quarantine or re-run required.** Seven of 11 omitted knobs were provably dead code under locked `p5_router_mode="legacy"` / `router_mode="mean_key_q"`, `adaptive_policy="fixed"` was factually true during G7, `phase5_oracle_mode=.none` and `native_prefill_chunk=0` were hardcoded/logged, `include_assistant_eos=false` is corroborated by exact assistant token counts, and `p5_pin_sink_blocks=1` stayed invariant across all 24 runs on single frozen binary `90202da6...`. All sealed G7-1..G7-7 results stand with explicit disclosure of `e8c9b3d9` boundary-exact `T-1` routing and the reconstructed v1 defaults above.
- **Code Remediation (`schema_version: 2`, `a0b52e9c`):**
  - Bumped `PROMOTION_LOCK_SCHEMA_VERSION = 2` in `src/conversion/phase5_lock.zig`, binding all **39 canonical sorted `OperatingPointLock` fields** (`OP_LOCK_V2_FIELD_COUNT = 39`, including all 11 newly bound knobs above) and supporting both `"causal_group_frontier"` and `"causal_group_frontier_boundary_exact"`.
  - Replaced hardcoded `adaptive_policy = "fixed"` with canonical derivation (`resolveAdaptivePolicyName`, `encodeAdaptiveMassThresholdMilli`) and fail-closed `validateAdaptivePolicyConsistency` (`error.AdaptivePolicyMismatch`).
  - Unified all 39-field + build-identity lock verification across G2 (`phase4_pipeline.zig`), G3 (`phase5_retrieval.zig`), G6 (`phase5_recgen.zig`), and G7 (`phase5_capability.zig`).
  - Strict confirmation verification rejects v1 locks (`error.UnsupportedPromotionLockSchemaVersion`), while read-only `loadAndVerifyPromotionLockFileForAudit` retains canonical SHA-256 verification for immutable historical v1 locks. Verified by `AWSP-P5-LOCK-V2` single-field mutation tests (`76/76` `AWSP-P5` PASS).

---

## 8. Conclusions & Prioritized Next Engineering Actions

Phase V established three durable results on `Qwen3.8-27B` without a single gradient step: (1) causal group frontier prefill + per-token `compressed_kv_int8` refresh + native v2 chat formatting eliminated the `1K–4K` multi-domain gap (`-0.27%` to `+0.10%` on sealed confirmation, `122/240` vs `120/240` capability with `0` regressions) and cut `16K–128K` PPL gaps by `3.8×–8.7×`; (2) Tier 1 lossless memory ownership eliminated `~10.9 GiB` of duplication so unpruned 64-layer PHOTON runs **below Native `kv=i8` memory at 128K** (`30.71` vs `31.24 GiB`) at **`3.21×` faster prefill** and **`2.59×` faster decode**; and (3) true two-pass rank-bounded subspace solving cut 27B analytical edit time `29.8×` and memory `3.11×`.

Three prioritized engineering items remain for any subsequent phase:
1. **`16K` needle & `16K–32K` PPL routing recall (`G7-5` `60%` @ 16K, `G7-4` `+4.18%` / `+6.51%`):** Because INT8 KV hit rate was `100.0%` throughout, mean-key pooling dilution across `928–1,984` blocks (`mean_key_q`) is the exact bottleneck — especially on multilingual and exact-fact single needles. Higher-selectivity post-RoPE query/key routing (e.g., learned-free multi-head max/extrema calibration or finer sub-block key sketches) is needed without hurting `15+ tok/s` decode speed.
2. **Streamed/chunked prefill rollovers (Finding 2):** Live profiling proved monolithic `prefill()` is already **`96.5%–98.1%` GPU-kernel-bound** (`1.9%–3.5%` host+sync overhead at `4K–128K`), so no monolithic-prefill sync rewrite is needed. For interactive streaming (`stepPrefillChunk()` / `appendTokens()`), batching per-span encoder token buffers in `ingestCausalHierSpan()` remains a clean Phase VI target (`-32,768` chunked rollover syncs at 128K).
3. **`true_1k` `H=512` single-window RecGen outlier (`3.926%`) & `128K` statistical power:** Diagnose the single confirmation window driving `true_1k` `worst_w = 3.926%` (mean `+0.106%`, `KL = 0.00012`) and expand contiguous `128K` confirmation coverage (`>= 8` independent documents across multiple domains) for formal CI-powered non-inferiority.
