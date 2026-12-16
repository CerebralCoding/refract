# REFRACT — Analytical PHOTON Conversion, Phase IV Report (`exp/wsp`)

- **Repository:** `https://github.com/CerebralCoding/refract`
- **Branch:** `exp/wsp` (reviewed Phase IV base `dcde24b5092539b2fc50e940b213ea22630d6735`; upstream `main` `2f31cc4dcbdaa2f35dd21bd0b2cd59f738a9aba8`, `0 behind / 7 ahead` at preflight)
- **Date:** 2026-12-15 / 2026-12-16
- **Hardware & OS:** Apple M5 Max (`18-core CPU`, `128 GiB` UMA), macOS `27.3` (Build `26C62`, SDK `27.3`), Native Zig `0.17.1` + Metal 4 + Apple Accelerate (`-Doptimize=ReleaseFast`)
- **Constraint:** Strictly gradient-free conversion and inference (forward-only activations, FP64 streaming primal / supervised-subspace analytical ridge, algebraic compression, deterministic validation selection; zero backpropagation, PyTorch, or MLX).
- **Machine-Readable Artifacts:** [PHASE4_SPEC.md](PHASE4_SPEC.md), [phase4_ledger.jsonl](phase4_ledger.jsonl) (`89` records), [phase4_control_manifest.json](phase4_control_manifest.json), [phase4_corpus_manifest.json](phase4_corpus_manifest.json). All Phase I/II/III checkpoints and `phase3_ledger.jsonl` remain byte-immutable.

---

## 1. Executive Summary & Gate Verdicts (`P4-G0a` – `P4-G7`)

Phase IV diagnosed **why** Phase III's reduced-depth `dec56` regressed out-of-domain and at long context, built native streaming analytical compilation + bounded-memory INT8 historical KV recall + 3-level disjoint hierarchical background attention, and evaluated the frozen promoted operating points once on an unseen 6-domain confirmation corpus (`confirm_manifest.json`, `sha256=3729f44179c1c618`).

| Gate | Objective | Verdict | Concise Verified Outcome |
|---|---|---|---|
| **P4-G0a** | Post-bugfix preflight & lifecycle | **PASS** | Preserved upstream `2f31cc4` fixes; added scoped Metal autorelease pools across compiler/eval loops; `AWSP-P4-G0a` lifecycle/plateau leak test + `QWEN4-6/24`, `AWSP`, `wsp`, `HETERO` all pass; post-fix controls frozen in `phase4_control_manifest.json`. |
| **P4-G0** | Multi-domain corpus & fail-closed manifests | **PASS** | Froze `6,760` docs (`13.50M` Qwen3.8 tokens) across 6 domains (excluding `18,007` Phase III docs, rejecting `72` dups); strict SHA-256 verification and complete-suite confirmation lock enforced natively in `phase4_corpus.zig`. |
| **P4-G1** | Memory-bounded streaming analytical solver | **PASS** | Constant-$O(f^2+fd)$ FP64 streaming primal (`cblas_dsyrk`/`dpotrf_`) + supervised subspace solver + pre-allocation UMA planner (`phase4_solver.zig`). Compiled 32K-row 27B `dec60` (`10.05 GiB` peak phys) and `dec56` (`11.91 GiB` peak phys) with zero swap; `AWSP-P4-G1` parity `<= 1e-10`. |
| **P4-G2** | Multi-domain depth & scale generalization | **PASS (with honest depth decision)** | Factorial (`WT2 2K -> Div 2K -> Div 32K` across `dec56`, `dec60`, `full-dec1`) proved 32K diverse primal improves `dec56` (`+20.86% -> +18.13%`), but single-token `ΔW_down` hits an irreducible recurrent-state pruning floor (`dec56 +18.1%`, `dec60 +7.4–9.2%`). Per §4.6, promoted 256K-capable unpruned **`p4_fulldec1_div_256k` (`64/64`, `+3.15%` dev 1K)** as primary quality backbone and retained `p4_dec56_div32k` as depth-pruned speed contrast. |
| **P4-G3** | Recall oracle A–F & bounded INT8 KV | **PASS (oracle + 1K); PARTIAL (4K/16K routing)** | Oracles proved stateless GDN rematerialization loses `-5pp` (1K), `-15pp` (4K), and **`-25pp` (16K: `66.7% -> 91.7%`)** even under 100% block recall (`Mode B -> Mode D`). Deployable `.compressed_kv_int8` achieves **`Kcos=0.9999, Vcos=0.9999`**, doubles decode speed under frequent refresh, boosts unseen 1K needles from `79.2%` (`19/24`) to **`91.7%` (`22/24`, `-8.3pp` vs Native, PASS)** and 16K from Phase III's `33.3%` (`2/6`) to **`75.0%` (`9/12`)** at `17.70 tok/s` (`+16%` vs Native). Remaining 4K/16K gap is `mean_key_q` `RecBlk@4` (`78.3%`/`87.5%`). |
| **P4-G4** | Hierarchical background & 16K decomposition | **PASS (runtime); PARTIAL (long PPL)** | Disjoint 3-level tree (`hier_l2`/`hier_adaptive`) cuts visited background nodes **`23.1×` at 16K (`963 -> 41.7`)** and **`110.5×` at 128K (`8,176 -> 74.0`)**, lifting 16K decode from `13.13` to **`17.32–18.39 tok/s`** (`ord p95` `287.7 -> 57.9ms`). Diagnostic Mode E (`dense_exact_kv_oracle`) proved **`+8.30%`** of the 16K PPL gap (`9.88 -> 10.70`) is an irreducible **SWA-only prefill drift floor**, while `K=16 + hier_adaptive + INT8 KV` cuts deployable 16K PPL from `11.87` to `11.59`. |
| **P4-G5** | Nested multi-window RecGen stability | **PASS (1K); PARTIAL (4K)** | On `dev 1k` (6w, `p=64`, nested `H=64..1024`), RecGen vs HierGen PPL delta is **`+0.008%` at `H=1024`** (`worst_w=+0.235%`, `KL=0.00023`, `top1=99.54%`, `low_enc=0`, 300× better than Phase III's `+2.38%`). On `dev 4k` (4w, `p=3072`), drift stays bounded (`KL=0.0095..0.0133`, `top1=96.9..98.1%`, `low_enc=0`), passing `H=64 (+0.18%)` and `H=1024 (+0.94%)` but transiently failing `+1%` at `H=256 (+1.65%)` and `H=512 (+1.13%)`. |
| **P4-G6** | One-shot unseen frozen confirmation | **PASS (1K PPL + 1K needles); FAIL (`4K–32K` PPL `<=5%`)** | Full unseen `confirm 1k` (`36/36` wins = `36,864` targets): **`+1.49%` 5-domain clean geomean** (`+0.81%..+2.16%` across all 5 clean domains, `18.09 tok/s`, `100%` INT8 KV hit rate, `0` lower-enc dispatches) and unseen 1K needles **`22/24 (91.7%)`**. Full unseen `confirm 4k/16k/32k` improved substantially over Phase III (`+15.93%` at 16K, `+25.08%` at 32K) while beating tuned Native `kv=i8` speed at 16K and 32K, but did not reach `<= +5%` PPL non-inferiority. |
| **P4-G7** | Quality-matched Pareto frontier | **PARTIAL (honest boundary)** | **No false Pareto win claimed at 16K–128K** because long-context PPL exceeds `+5%`. At 1K, `p4_fulldec1` `P4-OP-A` achieves near-native speed (`18.09` vs `18.52 tok/s`) with `+1.49%` PPL and `91.7%` needles. At 32K/128K, `P4-OP-A/B` beats tuned Native `kv=i8` by `1.24×–5.29×` prefill and `1.35×–3.47×` decode (`17.08–20.12 tok/s` vs `12.63 / 5.80 tok/s`), though tuned Native `kv=i8` (`27.9–31.0 GiB`) uses less total RAM than PHOTON (`36.9–39.9 GiB`) up to 128K due to PHOTON's hierarchy weight overhead. |

---

## 2. Post-Bugfix Preflight (`P4-G0a`) & Lifecycle Verification

All upstream `2f31cc4` changes were preserved intact. Replaying immutable checkpoints on the post-fix binary (`ReleaseFast`, macOS 27.3) reproduced Phase III WikiText-2 perplexity bit-identically (`Native=4.5355`, `dec56 OP-1=4.6995`, `full-dec1=4.6951`) while establishing post-fix timing/memory controls:
- `27B Native HINT8` (5× 1K wt2): `17.26 tok/s` `[16.95, 17.39]`, `phys=26.99 GiB`, `drv=26.59 GiB`.
- `27B dec56 OP-1` (5× 1K wt2): `17.66 tok/s` `[17.58, 17.71]`, `phys=35.05 GiB`, `trk=drv=34.74 GiB` (`low_enc=0`).
- `AWSP-P4-G0a` verified repeated `create -> prefill -> decode -> reset -> large->small -> deinit` cycles with thread-local LIFO `refract_metal_autorelease_pool_push/pop`, confirming flat steady-state allocation with zero leaks.

---

## 3. Multi-Domain Compilation Factorial (`P4-G1`, `P4-G2`)

### 3.1 Streaming Primal Solver Resource Scaling (`P4-G1`)
- `diverse_2048` (`dec56`, 8 edits): `final_val_comm=0.12230`, `cos=0.93909`, `dev_val_ppl=3.7456`, `peak_phys=15.75 GiB`.
- `diverse_32768` (`dec56`, 8 edits, exact FP64 primal vs `20 GiB` lower bound for old dual $N^2$ matrices alone): `final_val_comm=0.11162`, `cos=0.94526`, `dev_val_ppl=3.6812`, `prior_fb=0..55/5120`, **`peak_phys=11.91 GiB`** (`48 min` via Apple Accelerate AMX `cblas_sgemm` + `cblas_dsyrk`/`dpotrf_`).
- `diverse_32768` (`dec60`, `L12–15` `absorb_and_heal_next`, 2 edits): `final_val_comm=0.05613`, `cos=0.97201`, `dev_val_ppl=3.4777`, `prior_fb=0..2/5120`, **`peak_phys=10.05 GiB`** (`27.5 min`).
- `p4_fulldec1_div_256k` (`64/64`, `max_seq_len=262144`): `dev_val_ppl=3.3563`, `37.10 GiB`.

### 3.2 Controlled 6-Domain `dev 1k` Factorial (`12` Balanced Windows = `12,288` Targets, Fixed `OP-1`: `K=16, lightning_indexer, bg=none, fused-hint8`)

| Model | `dec[1]` ($L_{\mathrm{eff}}$) | Cal Data | `fineweb` | `dolma` | `code` | `math` | `multi` | **5-Dom Geomean ($\Delta$)** | Decode (`ord p95`) | `phys GiB` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native HINT8** | `64/64` (`64.0`) | Source | `7.101` | `8.441` | `2.474` | `1.519` | `23.705` | **`5.566` (`0.00%`)** | `17.37` (`67.4ms`) | `26.89` |
| Phase I `full-dec1` | `64/64` (`65.75`) | WT2 2K | `7.364` | `8.628` | `2.535` | `1.567` | `24.319` | **`5.723` (`+2.82%`)** | `15.86` (`155.4ms`) | `37.81` |
| **P4 `full-dec1` 256K** | **`64/64` (`65.75`)** | **Div 2K** | **`7.347`** | **`8.630`** | **`2.586`** | **`1.572`** | **`24.210`** | **`5.741` (`+3.15%`)** | **`16.93` (`61.0ms`)** | `37.81` |
| Phase II `dec60` | `60/64` (`61.75`) | WT2 2K | `7.596` | `9.223` | `2.574` | `1.678` | `25.109` | `5.975` (`+7.35%`) | `16.62` (`146.2ms`) | `36.38` |
| P4 `dec60` 256K | `60/64` (`61.75`) | Div 32K | `7.661` | `9.509` | `2.678` | `1.682` | `25.006` | `6.078` (`+9.20%`) | `18.47` (`55.4ms`) | `36.38` |
| Phase III `dec56` | `56/64` (`57.75`) | WT2 2K | `8.096` | `10.456` | `2.711` | `2.174` | `26.989` | `6.727` (`+20.86%`) | `17.70` (`136.3ms`) | `34.95` |
| P4 `dec56` div2K | `56/64` (`57.75`) | Div 2K | `8.002` | `10.378` | `2.749` | `2.050` | `26.738` | `6.628` (`+19.08%`) | `19.09` (`53.8ms`) | `34.95` |
| P4 `dec56` div32K | `56/64` (`57.75`) | Div 32K | `8.068` | `9.793` | `2.775` | `2.089` | `26.825` | `6.575` (`+18.13%`) | `18.47` (`65.2ms`) | `34.95` |

**Key Negative & Structural Findings (`P4-G2`):**
1. **Structural recurrent-state pruning floor:** Scaling calibration `16×` and diversifying across 6 domains improved `dec56` (`+20.86% -> +19.08% -> +18.13%`, cutting `dolma_prose` `-7.9pp` and `math` `-5.6pp`), yet static single-token $\Delta W_{\mathrm{down}}$ absorption cannot reconstruct deleted recurrent GDN state transitions (`+7.35%` floor at `dec60`, `+18.13%` at `dec56`). On `dec60 div32k`, lower validation $\lambda \approx 2.4$–$2.9$ produced larger weight norms ($\|\Delta W\|/\|W_0\| = 0.73$–$0.86$), increasing HINT8 quantization error relative to `p2_dec60` (`+9.20%` vs `+7.35%`). Only unpruned `full-dec1` (`64/64`) passed `<= +5%` on every clean domain (`+2.13%..+4.53%`), so `p4_fulldec1_div_256k` was promoted.
2. **Honest `chat` (`oasst1`) template mismatch:** Both Native (`13,180` dev / `13,600` confirm PPL) and PHOTON (`1,294`–`13,635` PPL) spiked on `chat` windows because Qwen3.8-27B's official `chat_template.jinja` expects `<|im_start|>assistant\n<think>\n\n</think>\n\n` for non-thinking turns, whereas `buildOasstChatText` emitted `<|im_start|>assistant\n` without `<think></think>` tags, placing the RLHF thinking model off-policy. Both all-6-domain and 5-clean-domain metrics are reported throughout without altering frozen manifests.

---

## 4. Recall Representation Isolation & Bounded INT8 Historical KV (`P4-G3`)

Matched A–F oracle sweeps on `p4_fulldec1_div_256k` (`K=4`, `development` partition; `1K`: 20t `bg=mean`, `4K`: 20t `bg=mean`, `16K`: 12t `bg=hier_l2`; note dev runs used CLI default `router_refresh=1`, highlighting per-token refresh cost):

| Mode | 1K Ans (`RecBlk`/`AllReq`) | 1K `Kcos`/`Vcos` | 1K tok/s | 4K Ans (`RecBlk`/`AllReq`) | 4K `Kcos`/`Vcos` | 4K tok/s | 16K Ans (`RecBlk`/`AllReq`) | 16K tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **F: Native HINT8** | `20/20` (`100%`) | — | `19.22` | `20/20` (`100%`) | — | `19.09` | `12/12` (`100%`) | `15.29` |
| **A: `mean_key_q` + stateless `H=16`** | `17/20` (`83.3`/`70.0%`) | `0.947`/`0.939` | `8.81` | `15/20` (`78.3`/`70.0%`) | `0.932`/`0.924` | `8.87` | `9/12` (`87.5`/`75.0%`) | `9.99` |
| **B: `needle_oracle` + stateless `H=16`** | `19/20` (`100`/`100%`) | — | `16.42` | `17/20` (`100`/`100%`) | — | `15.98` | **`8/12` (`66.7%`)** | `16.54` |
| **C: `fixedA` + `exact_kv_oracle`** | `13/20` (`83.3`/`70.0%`) | — | `18.28` | `12/20` (`78.3`/`70.0%`) | — | `17.77` | `9/12` (`87.5`/`75.0%`) | **`18.21`** |
| **D: `needle_oracle` + `exact_kv_oracle`** | **`20/20` (`100%`)** | — | `18.25` | **`20/20` (`100%`)** | — | `17.77` | **`11/12` (`91.7%`)** | **`18.28`** |
| **H: Halo `H=64` / `H=128` (stateless)** | `17/20` / `15/20` | `0.990`/`0.989` | `6.39`/`4.87` | `14/20` / `12/20` | `0.979`/`0.976` | `6.58`/`5.13` | — | — |
| **S: `compressed_kv_i8` (`256`/`512 MiB`)** | **`17/20` (`85.0%`)** | **`0.9999`/`0.9999`** | **`18.19`** | `13/20` (`65.0%`) | **`0.9999`/`0.9999`** | **`17.71`** | `9/12` / `9/12` (`75.0%`) | `10.35`/`12.59` |

- **Causal proof of representation loss:** Holding block selection fixed at 100% oracle (`B -> D`), restoring exact candidate post-RoPE K/V recovers `+5pp` (1K: `95% -> 100%`), `+15pp` (4K: `85% -> 100%`), and **`+25pp` (16K: `66.7% -> 91.7%`)**.
- **Halo vs bounded INT8 KV:** Extending stateless halo to `H=64`/`H=128` cuts decode to `4.9–6.6 tok/s` while leaving `K/V rel_l2 = 0.11–0.19`. Bounded `.compressed_kv_int8` achieves **`Kcos=0.9999`, `Vcos=0.9999` (`rel_l2 = 0.011`)**, doubles decode throughput (`17.7–18.2 tok/s` on hits), enforces strict memory caps (`255.9`/`511.9 MiB` at 16K with `ckv=231/1584` and `621/1431` transparent stateless fallback), and uses `0` lower-encoder dispatches.

---

## 5. Long-Context Hierarchical Background & Prefill-Drift Decomposition (`P4-G4`)

Matched `dev 16k` ablation (`4` contiguous Gutenberg windows = `2,048` targets, `--router-refresh 16`, `--fused-hint8`):

| Configuration (`dev 16k`, 4w) | PPL ($\Delta$ vs Native `f32`) | `avg_nodes` | Decode tok/s (`ord p95`) | `ckv` Hit | `phys GiB` |
|---|---:|---:|---:|---:|---:|
| **Native HINT8 (`kv=f32`)** | `9.8828` (`0.00%`) | — | `14.82` (`67.9ms`) | — | `28.84` |
| **Tuned Native HINT8 (`kv=i8`)** | `9.8857` (`+0.03%`) | — | `15.57` (`64.8ms`) | — | `27.39` |
| **Mode E (`dense_exact_kv_oracle`, all 15,360 K/V)** | **`10.7028` (`+8.30%`)** | `0` (dense) | `5.25` (`195.4ms`) | — | `39.82` |
| `p4_fulldec1` `K=4, bg=none, stateless` (`ref=1`) | `11.7539` (`+18.93%`) | `0.0` | `4.65` (`352.6ms`) | — | `37.82` |
| `p4_fulldec1` `K=4, bg=mean (flat), stateless` | `11.8673` (`+20.08%`) | `963.2` | `13.13` (`287.7ms`) | — | `37.82` |
| **`p4_fulldec1` `K=4, bg=hier_l2, INT8 KV 1GiB`** | `12.0303` (`+21.73%`) | **`41.7` (`23.1×` less)** | **`18.39` (`57.9ms`)** | `895/895` (`100%`) | `38.34` |
| **`p4_fulldec1` `K=16, bg=hier_adaptive (M=32), INT8 KV`** | **`11.5876` (`+17.25%`)** | `220.1` (`4.4×` less) | **`17.32` (`61.5ms`)** | `3042/3042` (`100%`) | `38.55` |
| `p4_fulldec1` `K=16, hier_adaptive, bias=-2.0` | `11.8836` (`+20.24%`) | `227.3` | `17.30` (`61.7ms`) | `3361/3361` | `38.55` |
| `p4_dec56_div32k` `K=16, hier_adaptive, INT8 KV` | `13.7916` (`+39.55%`) | `260.5` | **`19.48` (`54.2ms`)** | `2801/2801` | `35.60` |

**Causal finding:** Even attending densely to **100% of exact candidate post-RoPE K/V** during decode (`Mode E`) leaves a **`+8.30%`** PPL floor at 16K because SWA-only prefill (`W=128`) causes the 48 recurrent GDN states and stored K/V to drift over 15,360 tokens. Combining `K=16 + hier_adaptive (M=32, bias=0.0) + compressed_kv_int8` achieves the best deployable 16K PPL (`11.5876`) while slashing `ord p95` by `4.7×` (`287.7 -> 61.5ms`) and outpacing both Native `kv=f32` (`+16.9%`) and tuned Native `kv=i8` (`+11.2%`).

---

## 6. Nested Multi-Window RecGen Stability (`P4-G5`)

Evaluated on `p4_fulldec1_div_256k` (`P4-OP-A`) over identical continuation trajectories (`lower_enc_disp == 0`, zero NaN/Inf):

| Suite (`n_wins`, `prompt_len`) | `H=64` $\Delta$ (`worst_w`) | `H=256` $\Delta$ (`worst_w`) | `H=512` $\Delta$ (`worst_w`) | `H=1024` $\Delta$ (`worst_w`) | `H=1024` Mean KL (`max`) | `H=1024` Top-1 | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`dev 1k` (`6w`, `p=64`)** | `-0.024%` (`+0.20%`) | `-0.040%` (`+0.03%`) | `-0.058%` (`-0.03%`) | **`+0.008%` (`+0.24%`)** | **`0.00023`** (`0.177`) | **`99.54%`** | **PASS** |
| **`dev 4k` (`4w`, `p=3072`)** | `+0.179%` (`+2.75%`) | **`+1.645%` (`+6.38%`)** | **`+1.134%` (`+4.59%`)** | `+0.937%` (`+4.01%`) | `0.00949` (`7.829`) | `98.12%` | **PARTIAL** (`H=256/512 > 1%`) |

---

## 7. One-Shot Unseen Confirmation (`P4-G6`) & Efficiency Frontier (`P4-G7`)

### 7.1 Frozen Unseen Confirmation Suites (`confirm_manifest.json`, `sha256=3729f44179c1c618`, Complete Suites)

| Context (`Suite`) | Model / Config | Clean PPL ($\Delta$ vs Native) | All-Dom PPL | Prefill (s) | Decode tok/s (`ord p95`) | `avg_nodes` | `ckv` Hit | `phys GiB` | Quality Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1K (`36w`, `36,864` tgt)** | Native HINT8 (`kv=f32`) | `5.238` (`0.00%`, 30w) | `19.418` | `0.088` | `18.52` (`57.9ms`) | — | — | `26.89` | Reference |
| **1K (`36w`, `36,864` tgt)** | **`p4_fulldec1` `P4-OP-A`** | **`5.316` (`+1.49%`, 30w)** | `18.293` | `0.357` | `18.09` (`59.1ms`) | `21.5` | `150,543/150,543` | `37.84` | **PASS (`<= 5%`)** |
| **4K (`12w`, `12,288` tgt)** | Tuned Native (`kv=i8`) | `4.282` (`0.00%`, 10w) | `20.023` | `3.159` | `18.77` (`54.1ms`) | — | — | `27.12` | Reference |
| **4K (`12w`, `12,288` tgt)** | `p4_fulldec1` `P4-OP-A` | `5.016` (`+17.14%`, 10w) | `16.248` | `12.800` | `17.53` (`60.4ms`) | `147.6` | `49,277/49,277` | `38.00` | FAIL (`> 5%`) |
| **16K (`8w`, `4,096` tgt)** | Native (`kv=f32` / `kv=i8`) | `9.354` / `9.352` | — | `48.83` / `41.48` | `14.82` / `15.56` | — | — | `28.84` / `27.39` | Reference |
| **16K (`8w`, `4,096` tgt)** | `p4_fulldec1` `P4-OP-A` | `10.844` (`+15.93%`) | — | `62.19` | **`17.28`** (`61.6ms`) | `246.7` | `11,503/11,503` | `38.50` | FAIL (`> 5%`) |
| **32K (`8w`, `4,096` tgt)** | Tuned Native (`kv=i8`) | `8.187` (`0.00%`) | — | `159.95` | `12.63` (`79.7ms`) | — | — | `27.89` | Reference |
| **32K (`8w`, `4,096` tgt)** | `p4_fulldec1` `P4-OP-A` | `10.240` (`+25.08%`) | — | **`128.85` (`1.24×`)** | **`17.08` (`1.35×`, `62.3ms`)** | `312.9` | `12,646/12,646` | `39.15` | FAIL (`> 5%`) |
| **128K Smoke (`1w dev`, `256` tgt)** | Tuned Native (`kv=i8`) | `8.110` (`0.00%`) | — | `2,610.98` | `5.80` (`174ms`) | — | — | `30.96` | Reference |
| **128K Smoke (`1w dev`, `256` tgt)** | `p4_fulldec1` `P4-OP-B` | `10.320` (`+27.26%`) | — | **`552.45` (`4.73×`)** | **`17.67` (`3.05×`, `60.2ms`)** | **`74.0` (`110.5×`)** | `36/40` (`90%`) | `39.94` | Smoke (`> 5%`) |
| **128K Smoke (`1w dev`, `256` tgt)** | `p4_dec56_div32k` `P4-OP-B` | `10.716` (`+32.13%`) | — | **`493.31` (`5.29×`)** | **`20.12` (`3.47×`, `52.4ms`)** | **`71.8` (`113.9×`)** | `38/42` (`90%`) | `36.93` | Smoke (`> 5%`) |

**Unseen `confirm 1k` per-domain breakdown (`p4_fulldec1` `P4-OP-A` vs Native `kv=f32`, `6` windows/domain):**
- `fineweb_edu`: `10.083` vs `9.960` (**`+1.23%`**); `dolma_prose`: `8.487` vs `8.336` (**`+1.81%`**); `code`: `1.751` vs `1.714` (**`+2.16%`**); `math`: `2.739` vs `2.717` (**`+0.81%`**); `multilingual`: `10.337` vs `10.194` (**`+1.40%`**); off-policy `chat`: `8,834.0` vs `13,600.2`.

### 7.2 Unseen Confirmation Needle Retrieval (`--allow-confirmation`, `K=4`, `bg=hier_l2`, `--router-refresh 16`)

| Context (`Trials`) | Native HINT8 | Stateless `A` (`H=16`) | **Phase IV `S` (`compressed_kv_int8`)** | `RecBlk@4` / `AllReq` | `Kcos`/`Vcos` | Decode (`S` vs `Native`) |
|---|---:|---:|---:|---:|---:|---:|
| **1K (`24t`)** | `24/24` (`100%`) | `19/24` (`79.2%`) | **`22/24` (`91.7%`, `+12.5pp` vs A)** | `85.4%` / `75.0%` | `0.9999` / `0.9999` | `18.38` vs `19.33` |
| **4K (`20t`)** | `20/20` (`100%`) | `12/20` (`60.0%`) | `13/20` (`65.0%`, `+5.0pp` vs A) | `78.3%` / `70.0%` | `0.9999` / `0.9999` | `18.32` vs `19.10` |
| **16K (`12t`)** | `12/12` (`100%`) | `9/12` (`75.0%`) | **`9/12` (`75.0%`, `>2×` Phase III `2/6`)** | `87.5%` / `75.0%` | — | **`17.70` vs `15.26` (`+16%`)** |

### 7.3 42-Task Capability Screen (Small-N Smoke, Not Statistically Powered)
- **Native HINT8:** `32/42` (`math=6/12, ifeval=6/8, code=5/6, factual=15/16`).
- **`p4_fulldec1_div_256k` (`P4-OP-A`):** `30/42` (`math=7/12, ifeval=4/8, code=5/6, factual=14/16, low_enc=0`).
- **`p4_dec56_div32k` (`P4-OP-A`):** `38/42` (`math=11/12, ifeval=7/8, code=6/6, factual=14/16, low_enc=0`).

---

## 8. Conclusions & Next Testable Hypotheses

Phase IV successfully closed the short-context multi-domain generalization gap (`+1.49%` across 30,720 unseen targets, `91.7%` unseen 1K needles), proved the representation-loss mechanism causally (`+25pp` at 16K under oracle selection), eliminated stateless recall latency spikes via bounded INT8 historical KV (`Kcos=0.9999`), and achieved `110.5×` background node reduction at 128K (`17.67–20.12 tok/s` vs tuned Native `kv=i8` `5.80 tok/s`). Two concrete mechanisms remain for future work:
1. **Prefill-time sparse/hierarchical attention (`+8.30%` 16K Mode E floor):** Periodic or chunk-boundary sparse recall during tiled SWA prefill is needed to stop GDN recurrent states from drifting over `4K–128K` prompts without reverting to quadratic prefill.
2. **Higher-recall query-aware routing (`RecBlk@4 = 78–87%`):** Multi-query/entity-aware routing across prompt suffix tokens (plus larger `K` enabled cheaply by `compressed_kv_int8`) is needed to lift `4K/16K` retrieval from `65–75%` toward Mode D's `91.7–100%` ceiling.
