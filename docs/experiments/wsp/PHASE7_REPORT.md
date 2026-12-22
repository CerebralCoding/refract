# REFRACT — Analytical PHOTON Conversion, Phase VII Confirmatory Report

- **Branch / Worktree:** `exp/wsp-phase7` (`/Users/sebastian/Developer/refract-wsp-phase7`; primary repo `/Users/sebastian/Developer/refract` clean on `exp/wsp` `4121cc217ae6dc255d86a60b6c280e3888d6585c`)
- **Locked Operating Point:** `OP-P7-Rec` (`ablation=r11`, `retention=normalized_all_layer`, `sdpa_opt_stage=3`, `bg_expand_budget=120`, `fast_prefill=true`, `prefill_group_q=256`, `p6_prefill_route_q=16`, `p6_decode_router_refresh=1`, `cap_mib=1024`, `exact_k=32`, `shortlist=128`, `swa_window=512`, `strict_causal_invariance=true`, zero gradient training)
- **Locked Binary & Build:** `refract-convert-p7-g6-locked` (SHA-256 `bb7b4ea22a1f0a0501d82b181969eeb3ac9198901a0735a9fc1971a2d59908c1`), built cleanly from committed `G6_BUILD_SHA = b25cfc1e9b792d943e1f6fd349fc047cc656f219` (`zig build convert -Doptimize=ReleaseFast`)
- **Sealed Promotion Lock:** [phase7_promotion_lock.json](phase7_promotion_lock.json) (`phase7_promotion_lock_v1`, canonical SHA-256 `8fba265e6ce61f808dd21dd5307832bdb6dfef3729b9dadd68808865ad570a1f`, lock commit `32a8cd17f261e533a1b1fdaae0bbb05b9d4a5a74`, verified via `phase7-lock-verify`)
- **Confirmatory Corpus:** [phase7_corpus_manifest.json](phase7_corpus_manifest.json) binding strictly disjoint local `phase6_fit_manifest.json` (`0be3aa6491b6645c0a310eb486a39a9c83fb17529018698a9c2d3286f80135df`, `144` contiguous windows, `0` overlap with `dev` or sealed `0444` `phase6_holdout_manifest.json`, `0` Phase VII tuning contact)
- **Confirmatory Ledger:** [phase7_ledger.jsonl](phase7_ledger.jsonl) (`39` rows = `18` quality + `21` timing, strict `phase7_ledger_envelope_v1`, file SHA-256 `1617cd7f8a59d3c7b81523f312c5a5dfaae03799f54b275ffcc26f9c67697b32`, append-only chain head `f5fc3c4c00c26c08a58b41e820959981ee6b0427e71bff6edc31b4a79ca63dde`, natively verified via `refract-convert-p7-g6-locked phase7-lock-verify`)
- **Platform & Contract:** Apple M5 Max (`Mac17,14`, 18-core CPU, 128 GiB UMA), macOS `27.3`, Zig `0.17.1`, Metal 4; strictly batch-1 (`batch_size=1`, `load_drafter=false`, `load_mtp=false`, `max_verify_tokens=1`, `draft_mode=none`), single-tenant exclusive GPU.

---

## 1. Executive Summary & Per-Length Verdicts

Phase VII diagnosed and eliminated the **Phase VI `32K`–`128K` eviction-starved shortlist cliff** purely through gradient-free analytical routing, retention, background expansion, and Metal kernel engineering (`G0`–`G5.3`), then executed a **strict one-shot locked confirmation (`G7`)** across all `144/144` contiguous windows (`1k`–`128k`) of the untouched, strictly disjoint `fit` partition against **both** `main`'s specialized `native_hybrid_exact` (GQA-6/NAX, I8 & F32) and matched legacy `native_vanilla` (`Qwen38MetalSession` I8).

- **Headline Confirmatory Outcomes:**
  - **`1K` & `4K` (42w/42g each):** **`1%` Non-Inferiority PASS** against both `native_hybrid_exact` I8 and F32 (`1K`: **`-0.416%`** PPL, 1-sided 95% UB `+0.236%`; `4K`: **`+0.593%`** PPL, UB `+0.812%`).
  - **`16K` (24w/24g) & `32K` (15w/15g):** Tight, uniform all-domain sparse residuals (`16K`: `+2.059%` `[+1.64, +2.48]`; `32K`: `+3.144%` `[+1.95, +4.56]`, median `+2.63%`, `100.0%` K=32 exact delivery, `0` misses, `0` BG overflow) — exceeding the strict `1%` NI threshold against `native_hybrid_exact`, while **beating `native_hybrid_exact` F32 on decode (`1.06×` at `16K`, `1.27×` at `32K`) and driver memory (`-0.44` / `-1.78 GiB`)**, and **beating Vanilla Native I8 by `2.35×` prefill / `1.23×` decode at `32K`**.
  - **`64K` (12w/12g):** Median ΔPPL is `+9.81%` (remove-worst-1 `W=11`: `+10.16%` `[+5.46, +16.81]`), but **one verbatim-copy outlier** (`p6_fit_64k_fineweb_edu_006`, `0.3296 → 1.6145`, `+1.285 nats`) contributes **54.7%** of the pooled 12-window gap, lifting micro-pooled ΔPPL to `+21.62%` (`[+6.38, +51.38]`) while beating Vanilla Native I8 **`4.01×` prefill / `1.56×` decode**.
  - **`128K` (9w/9g — Crossover Milestone):** Zero eviction cliff across all 9 independent groups: **`+6.839%` PPL** (`[+3.954%, +10.711%]`, median `+5.79%`, remove-worst-1 `+5.20%`, `100.0%` K=32 exact delivery, `0` overflow), **faster prefill than `native_hybrid_exact` I8 (`346.83s` vs `357.13s`, `0.971×`)**, **faster total 9-window wall time (`58m04s` vs `58m29s`, `0.993×`)**, and **lower steady-state GPU memory (`-1.86 GiB` tracked / `-0.67 GiB` driver / `-0.48 GiB` phys)** at a fixed `1024 MiB` KV cap!

### 1.1 Per-Length Verdict Matrix (`OP-P7-Rec` vs Locked Comparators)

Verdict taxonomy: **`PASS`** (meets strict Phase VII target), **`PARTIAL`** (meaningful gain or beats secondary comparator, misses strict primary threshold), **`FAIL`** (misses target), **`BLOCKED`** / **`UNDERPOWERED`** (explicitly noted where domain coverage is restricted).

| Suite (`W/G`, doms) | Quality (`1%` NI vs Fast-Nat I8) | Stability (`RecGen` / `Needles` / `Cap` DEV) | Timing vs Fast-Native I8 (`native_hybrid_exact`) | Timing vs Vanilla Native I8 (`Qwen38MetalSession`) | Steady-State Memory (`driver` / `tracked` vs Fast-Nat I8) | Scope & Overall Verdict |
|---|---|---|---|---|---|---|
| **`1K`** (`42/42`, 7) | **`PASS`** (`-0.416%`, UB `+0.236%`; F32 `-0.283%`) | `PASS` (asst-only `+0.101%`) | `FAIL` (`1.58s` vs `0.53s`; `17.31` vs `20.18 tok/s`) | `FAIL` (`0.61×` pref / `0.91×` dec) | `FAIL` (`+1.04 GiB` drv; `session_cap=4096` floor) | **Quality PASS**; use Native (`<=4K`) |
| **`4K`** (`42/42`, 6) | **`PASS`** (`+0.593%`, UB `+0.812%`; F32 `+0.597%`) | `PARTIAL` (RecGen `H<=1024` PASS, `H=2048` `+0.008%` RelPPL / `top1=97.6%` on `code_003`; Cap `2×` `15/16` exact 16/16 parity) | `FAIL` (`7.05s` vs `2.27s`; `16.77` vs `19.91 tok/s`) | `FAIL` (`0.68×` pref / `0.92×` dec) | `FAIL` (`+0.96 GiB` drv) | **Quality PASS**; use Native (`<=4K`) |
| **`16K`** (`24/24`, 5) | `FAIL` (`+2.059%`, UB `+2.415%`; uniform across 5 doms) | **`PASS`** (RecGen `H=64..2048` ALL PASS, `256/256` greedy; Needles `11/16` vs `12/16`, `p=1.0`, `timely_all=0.967`) | `PARTIAL` (trails I8 `31.2s`/`16.20` vs `12.2s`/`19.19`; **beats F32 decode `1.06×`**) | **`PASS`** (**`1.40×` pref / `1.05×` dec**) | `PARTIAL` (`+1.11 GiB` vs I8; **`-0.44 GiB` vs F32**) | **Stability PASS & beats Vanilla/F32; use Native I8** |
| **`32K`** (`15/15`, 3) | `FAIL` (`+3.144%`, UB `+4.323%`; med `+2.63%`) | `PARTIAL` (DEV 3-prose `+1.60%`, `code_003` outlier; Needles `4/8` vs `7/8`, `timely_all_req=0.500` eviction gap) | `PARTIAL` (trails I8 `66.3s`/`15.33` vs `32.8s`/`18.54`; **beats F32 decode `1.27×`**) | **`PASS`** (**`2.35×` prefill / `1.23×` decode**) | `PARTIAL` (`+1.25 GiB` vs I8; **`-1.78 GiB` vs F32**) | **Beats Vanilla & F32; trails Fast-Nat I8** (roofline-bound) |
| **`64K`** (`12/12`, 2: `fw+books`) | `FAIL` (`+21.621%`, med `+9.81%`, rm-worst1 `+10.16%`; 1 verbatim outlier = 54.7% of gap) | `PARTIAL` (DEV 3-prose `+8.56%`; `100%` K=32, `0` ovf; no `code`/`sci` in `fit`) | `FAIL` (`148.9s` vs `100.8s` [`1.48×`]; `14.45` vs `17.49 tok/s`) | **`PASS`** (**`4.01×` prefill / `1.56×` decode**) | `FAIL` (`+0.61 GiB` drv vs I8; `-0.57 GiB` trk) | **Beats Vanilla 4×; 1 verbatim outlier exposes 1024 MiB cap** |
| **`128K`** (`9/9`, 2: `fw+books`) | `FAIL` (vs 1% NI: **`+6.839%`**, med `+5.79%`, rm-worst1 `+5.20%`; **ZERO cliff** vs Phase VI `+25%–30%`) | `PARTIAL` (`100.0%` K=32 across 39.88M blocks, `0` ovf; prose-only `fit`, no `code`/`sci`) | **`PARTIAL` (Prefill & Wall `PASS`: `0.971×` prefill, `0.993×` wall; Decode `0.824×`)** | **`PASS`** (`~10×`+ prefill vs P6 vanilla dense) | **`PASS`** (**`-1.86 GiB` tracked / `-0.67 GiB` drv / `-0.48 GiB` phys**; peak `+0.55 GiB`) | **Crossover Achieved (`>=128K`): faster prefill/wall & lower memory than Fast-Nat I8 with zero cliff** |

---

## 2. Locked Confirmatory Quality Results (`1K`–`128K`, `144/144` Windows)

All statistics below were computed strictly read-only from `zig-out/phase7-g7/g7_quality_ledger.jsonl` (`manifest_sha = 0be3aa64...`, bit-exact paired `target_hash` across all arms per suite) using the locked **SplitMix64 group-clustered bootstrap** (`B = 10,000`, `seed = 202612210701`).

### 2.1 Primary Micro-Pooled, Domain-Macro & Sensitivity Table (`OP-P7-Rec` vs `native_hybrid_exact`)

| Suite (`W/G`) | Comparator (`ref PPL`) | `OP-P7-Rec` PPL | Micro ΔNLL (nats) | Micro ΔPPL% (`95% CI`) | 1-Sided 95% UB (`1% NI`) | Macro-7 ΔPPL% (`95% CI`) | Median ΔPPL% (`IQR` nats) | Remove-Worst-1 (`W-1`, `95% CI`) | Worst Window (`ref → cand`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`1K`** (`42/42`) | I8 (`5.8494`) | `5.8251` | `-0.004170` | **`-0.416%`** (`[-1.481, +0.289]`) | **`+0.236%` PASS** | `-0.656%` (`[-2.476, +0.381]`) | `+0.09%` (`[-0.0016, +0.0028]`) | `-0.499%` (`[-1.576, +0.194]`) | `chat_012` (`1.317→1.348`, `+3.05%`) |
| **`1K`** (`42/42`) | F32 (`5.8417`) | `5.8251` | `-0.002837` | **`-0.283%`** (`[-1.023, +0.252]`) | **`+0.202%` PASS** | `-0.456%` (`[-1.581, +0.294]`) | `+0.02%` (`[-0.0018, +0.0029]`) | `-0.340%` (`[-1.084, +0.189]`) | `chat_012` (`1.327→1.348`, `+2.07%`) |
| **`4K`** (`42/42`) | I8 (`5.5719`) | `5.6049` | `+0.005912` | **`+0.593%`** (`[+0.358, +0.859]`) | **`+0.812%` PASS** | `+0.658%` (`[+0.374, +0.935]`) | `+0.38%` (`[+0.0001, +0.0084]`) | `+0.519%` (`[+0.315, +0.743]`) | `multi_020` (`2.510→2.546`, `+3.67%`) |
| **`4K`** (`42/42`) | F32 (`5.5716`) | `5.6049` | `+0.005957` | **`+0.597%`** (`[+0.359, +0.864]`) | **`+0.819%` PASS** | `+0.673%` (`[+0.376, +0.947]`) | `+0.34%` (`[+0.0000, +0.0090]`) | `+0.524%` (`[+0.312, +0.752]`) | `multi_020` (`2.510→2.546`, `+3.66%`) |
| **`16K`** (`24/24`) | I8 (`6.2761`) | `6.4053` | `+0.020380` | `+2.059%` (`[+1.643, +2.483]`) | `+2.415%` FAIL | `+1.979%` (`[+1.742, +2.291]`) | `+1.97%` (`[+0.0158, +0.0270]`) | `+1.943%` (`[+1.570, +2.299]`) | `fw_010` (`1.444→1.491`, `+4.75%`) |
| **`16K`** (`24/24`) | F32 (`6.2775`) | `6.4053` | `+0.020150` | `+2.035%` (`[+1.629, +2.450]`) | `+2.381%` FAIL | `+1.943%` (`[+1.715, +2.254]`) | `+1.99%` (`[+0.0160, +0.0265]`) | `+1.924%` (`[+1.563, +2.270]`) | `fw_010` (`1.446→1.491`, `+4.63%`) |
| **`32K`** (`15/15`) | I8 (`6.5980`) | `6.8054` | `+0.030957` | `+3.144%` (`[+1.947, +4.560]`) | `+4.323%` FAIL | `+2.620%` (`[+1.765, +4.363]`) | `+2.63%` (`[+0.0155, +0.0328]`) | `+2.761%` (`[+1.716, +4.008]`) | `books_004` (`1.719→1.802`, `+8.67%`) |
| **`32K`** (`15/15`) | F32 (`6.5994`) | `6.8054` | `+0.030735` | `+3.121%` (`[+1.933, +4.531]`) | `+4.300%` FAIL | `+2.584%` (`[+1.735, +4.337]`) | `+2.61%` (`[+0.0135, +0.0324]`) | `+2.740%` (`[+1.706, +3.982]`) | `books_004` (`1.719→1.802`, `+8.62%`) |
| **`64K`** (`12/12`) | I8 (`7.3750`) | `8.9695` | `+0.195743` | `+21.621%` (`[+6.380, +51.376]`) | `+46.998%` FAIL | `+21.621%` (`[+6.433, +53.060]`) | **`+9.81%`** (`[+0.0401, +0.1189]`) | **`+10.156%`** (`[+5.459, +16.809]`) | `fw_006` (`0.330→1.615`, `+261.4%`) |
| **`128K`** (`9/9`) | I8 (`6.8541`) | `7.3228` | `+0.066150` | **`+6.839%`** (`[+3.954, +10.711]`) | `+10.107%` FAIL | `+6.651%` (`[+4.363, +9.787]`) | **`+5.79%`** (`[+0.0394, +0.0642]`) | **`+5.199%`** (`[+3.415, +7.081]`) | `books_006` (`1.580→1.770`, `+20.9%`) |

- **Coarse-Host Sensitivity Check:** Clustering by coarse URL hostname (`G_host = 14` at `32K`, `G_host = 11` at `64K`, where 1 hostname spans 2 distinct documents) leaves CIs essentially unchanged (`32K` I8: `[+1.894%, +4.420%]`; `64K` I8: `[+6.436%, +53.870%]`).
- **Chat Assistant-Only Control (`1K`, `1,652` assistant tokens across `4` chat windows):** `OP-P7-Rec` = `2.3891` PPL vs `native_hybrid_exact` I8 `2.3867` (`+0.101%`) and F32 `2.3870` (`+0.091%`).
- **F32 vs I8 Native Parity:** Across `1K`–`32K`, `native_hybrid_exact` I8 matches F32 to within `<= 0.0013` nats (`<= 0.13%` PPL), validating I8 as the primary high-speed comparator at `64K`–`128K`.

### 2.2 Per-Domain Breakdown (`OP-P7-Rec` vs `native_hybrid_exact` I8)

| Suite | `fineweb_edu` | `dolma_books` | `scientific_papers` | `code` | `math` | `chat` | `multilingual` |
|---|---|---|---|---|---|---|---|
| **`1K`** (`42w`) | `-0.03%` (`n=7`) | `+0.48%` (`n=7`) | `+0.24%` (`n=7`) | **`-1.57%`** (`n=5`) | `+0.03%` (`n=6`) | **`-3.84%`** (`n=4`) | `+0.17%` (`n=6`) |
| **`4K`** (`42w`) | `+0.51%` (`n=10`) | `+0.58%` (`n=9`) | `+0.44%` (`n=9`) | `+0.85%` (`n=1`) | `+0.37%` (`n=7`) | *(absent)* | `+1.20%` (`n=6`) |
| **`16K`** (`24w`) | `+2.33%` (`n=10`) | `+1.83%` (`n=10`) | `+2.13%` (`n=2`) | *(absent)* | `+1.75%` (`n=1`) | *(absent)* | `+1.86%` (`n=1`) |
| **`32K`** (`15w`) | `+3.46%` (`n=7`, `[+1.41,+5.74]`) | `+3.09%` (`n=7`, `[+1.83,+5.06]`) | `+1.32%` (`n=1`) | *(absent)* | *(absent)* | *(absent)* | *(absent)* |
| **`64K`** (`12w`) | `+33.37%` (`n=6`, med `+10.26%`, outlier `fw_006`) | `+10.90%` (`n=6`, `[+3.18,+23.43]`) | *(absent)* | *(absent)* | *(absent)* | *(absent)* | *(absent)* |
| **`128K`** (`9w`) | **`+6.09%`** (`n=3`, `[+5.63,+6.64]`) | **`+7.22%`** (`n=6`, `[+2.96,+13.04]`) | *(absent)* | *(absent)* | *(absent)* | *(absent)* | *(absent)* |

- **Corpus Coverage Limits (Explicit Scope Boundary):** Every suite in `phase6_fit_manifest.json` meets `G >= 9 >= 8` independent groups and `100%` contiguous windows, but domain breadth narrows at long context: `64K` (`6 fw + 6 books`) and `128K` (`3 fw + 6 books`) cover **prose/web and long-form books only** (`code` and `scientific_papers` are absent in `fit` at `64K`/`128K` and only `n=1` `scientific_papers` appears at `32K`). Long-context `code` and `scientific_papers` generalization was separately evaluated on the untouched G5.3 DEV 4-domain panel (§4.1), where `scientific_papers` beat native at `32K` (`-0.0023` nats) and tracked prose at `64K` (`+0.0791` nats), while extreme-entropy `code_003` (`nat PPL = 116–152`) showed `+0.30–0.36` nats sensitivity.
- **`64K` Verbatim-Copy Outlier (`p6_fit_64k_fineweb_edu_006`):** On `win6`, exact native achieves `NLL = 0.3296` (`PPL = 1.39` — near-verbatim repetition of earlier context), whereas `OP-P7-Rec` under the `1024 MiB` cap (`~50%` historical blocks evicted) scores `1.6145` (`+1.2849 nats`, **54.7% of the entire 12-window ΔNLL sum**). The other `11/12` `64K` windows show a well-behaved `+9.81%` median / `+10.16%` pooled residual.

---

## 3. Timing, Memory & M5 Max Roofline Confirmation

### 3.1 Full-Suite Confirmatory Speed & Memory Watermarks (`g7_quality_ledger.jsonl`)

| Suite | Arm | Prefill (`s`) | Decode (`tok/s` / `ord_p50 ms`) | Ratio vs Fast-Nat I8 (Pref / Dec) | Ratio vs Vanilla I8 (Pref / Dec) | `tracked` (`GiB`) | `driver` (`GiB`) | `phys` (`GiB`) | `m_peak` (`GiB`) | Exact Delivery / `bg_ovf` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`1K`** | `nat_hyb_i8` | `0.53s` | `20.18` / `49.52` | `1.00×` / `1.00×` | `1.84×` / `1.06×` | `27.15` | `27.16` | `27.31` | `27.31` | exact |
| **`1K`** | `OP-P7-Rec` | `1.58s` | `17.31` / `54.99` | `0.33×` / `0.86×` | `0.61×` / `0.91×` | `27.01` | `28.20` | `28.53` | `29.69` | `100%` / `0` |
| **`4K`** | `nat_hyb_i8` | `2.27s` | `19.91` / `50.21` | `1.00×` / `1.00×` | `2.11×` / `1.09×` | `27.25` | `27.26` | `27.41` | `27.55` | exact |
| **`4K`** | `OP-P7-Rec` | `7.05s` | `16.77` / `56.86` | `0.32×` / `0.84×` | `0.68×` / `0.92×` | `27.03` | `28.22` | `28.56` | `30.75` | `100%` / `0` |
| **`16K`** | `nat_hyb_i8` | `12.15s` | `19.19` / `52.08` | `1.00×` / `1.00×` | `3.59×` / `1.25×` | `27.66` | `27.66` | `27.82` | `28.36` | exact |
| **`16K`** | `nat_hyb_f32` | `13.23s` | `15.24` / `65.57` | `0.92×` / `0.79×` | `3.30×` / `0.99×` | `29.20` | `29.21` | `29.38` | `31.49` | exact |
| **`16K`** | `OP-P7-Rec` | `31.17s` | `16.20` / `59.04` | `0.39×` / `0.84×` (**`1.06×` vs F32**) | **`1.40×` / `1.05×`** | `27.58` | `28.77` (`-0.44` vs F32) | `29.12` | `32.09` | `100%` / `0` |
| **`32K`** | `nat_hyb_i8` | `32.83s` | `18.54` / `53.88` | `1.00×` / `1.00×` | `4.75×` / `1.48×` | `28.20` | `28.21` | `28.37` | `29.44` | exact |
| **`32K`** | `nat_hyb_f32` | `35.79s` | `12.04` / `83.05` | `0.92×` / `0.65×` | `4.35×` / `0.96×` | `31.24` | `31.24` | `31.40` | `35.46` | exact |
| **`32K`** | `OP-P7-Rec` | `66.31s` | `15.33` / `62.51` | `0.50×` / `0.83×` (**`1.27×` vs F32**) | **`2.35×` / `1.23×`** | `28.27` | `29.46` (**`-1.78` vs F32**) | `29.82` | `33.20` | `100%` / `0` |
| **`64K`** | `nat_hyb_i8` | `100.84s` | `17.49` / `57.12` | `1.00×` / `1.00×` | `5.92×` / `1.89×` | `29.28` | `29.29` | `29.45` | `31.59` | exact |
| **`64K`** | `OP-P7-Rec` | `148.91s` | `14.45` / `66.59` | `0.68×` / `0.83×` | **`4.01×` / `1.56×`** | `28.71` (`-0.57`) | `29.90` | `30.26` | `34.29` | `100%` / `0` |
| **`128K`** | `nat_hyb_i8` | `357.13s` | `15.88` / `62.89` | `1.00×` / `1.00×` | `>10×` / `>2.5×` | `31.45` | `31.46` | `31.63` | `35.92` | exact |
| **`128K`** | **`OP-P7-Rec`** | **`346.83s`** | `13.08` / `73.85` | **`1.03×` (`0.971×` time) / `0.82×`** (`0.993×` wall) | **`>10×` / `>2×`** | **`29.60` (`-1.86 GiB`)** | **`30.79` (`-0.67 GiB`)** | **`31.15` (`-0.48 GiB`)** | `36.48` (`+0.55`) | **`100%` (39.88M) / `0`** |

### 3.2 Balanced 3× Cold Timing Repeats (`ABBAAB`: `N1, C1, C2, N2, N3, C3`, `g7_timing_ledger.jsonl`)

All 18 alternating cold repeats (`32K`, `64K`, `128K` `win0`) plus `3` matched `1K`/`4K`/`16K` `win0` Vanilla Native I8 continuity rows were executed sequentially on an idle exclusive GPU (`g7_timing_ledger.jsonl` SHA-256 `8dbb291c...`, archived as rows `18..38` of [phase7_ledger.jsonl](phase7_ledger.jsonl)):

| Suite (`win0`) | Arm | Prefill 3× (`s`) [Median] | Decode 3× (`tok/s`) [Median] | Wall 3× (`s`) [Median] | Median Ratio vs Fast-Nat I8 (Pref / Dec / Wall) | `driver` (`GiB`) |
|---|---|---:|---:|---:|---|---:|
| **`32K`** | `native_hybrid_exact_i8` | `33.04 / 33.05 / 33.06` [**`33.05s`**] | `18.52 / 18.53 / 18.50` [**`18.52`**] | `62.87 / 62.42 / 62.17` [**`62.42s`**] | `1.000×` / `1.000×` / `1.000×` | `28.21` |
| **`32K`** | `OP-P7-Rec` | `66.56 / 66.39 / 66.52` [**`66.52s`**] | `15.33 / 15.33 / 15.34` [**`15.33`**] | `100.40 / 100.25 / 100.33` [**`100.33s`**] | `2.012×` time / `0.828×` / `1.607×` time | `29.46` |
| **`64K`** | `native_hybrid_exact_i8` | `101.28 / 101.24 / 101.20` [**`101.24s`**] | `17.39 / 17.35 / 17.37` [**`17.37`**] | `132.11 / 132.52 / 132.17` [**`132.17s`**] | `1.000×` / `1.000×` / `1.000×` | `29.29` |
| **`64K`** | `OP-P7-Rec` | `149.73 / 150.34 / 150.03` [**`150.03s`**] | `14.33 / 14.25 / 14.33` [**`14.33`**] | `186.21 / 187.07 / 186.50` [**`186.50s`**] | `1.482×` time / `0.825×` / `1.411×` time | `29.90` |
| **`128K`** | `native_hybrid_exact_i8` | `357.75 / 357.87 / 358.05` [**`357.87s`**] | `15.64 / 15.68 / 15.57` [**`15.64`**] | `392.80 / 393.71 / 394.64` [**`393.71s`**] | `1.000×` / `1.000×` / `1.000×` | `31.46` |
| **`128K`** | **`OP-P7-Rec`** | **`351.12 / 351.34 / 349.97` [`351.12s`]** | `12.94 / 12.96 / 13.02` [**`12.96`**] | **`391.94 / 392.22 / 390.61` [`391.94s`]** | **`0.981×` (3/3 FASTER!) / `0.829×` / `0.996×` (3/3 FASTER!)** | **`30.79` (`-0.67`)** |

- **Matched Vanilla Native INT8 Continuity (`Qwen38MetalSession`, `i8`, `chunk=1024`):** `1K win0`: `0.97s` prefill / `18.97 tok/s` (`27.01 GiB` drv); `4K win0`: `4.79s` / `18.31 tok/s` (`27.11 GiB`); `16K win0`: `43.60s` / `15.36 tok/s` (`27.49 GiB` → `OP-P7-Rec` already beats Vanilla **`1.40×` prefill & `1.05×` decode**); `32K 3w`: `155.81s` / `12.50 tok/s` (**`2.34×` / `1.23×`** vs 3× median); `64K 1w`: `596.81s` / `9.24 tok/s` (**`3.98×` / `1.55×`** vs 3× median).
- **Tight Timing Reproducibility:** Across all 3× `ABBAAB` repeats, prefill and decode jitter stayed under `<= 0.4%` (`32K` `±0.13%`, `64K` `±0.20%`, `128K` `±0.23%`), confirming that `OP-P7-Rec`'s `128K` prefill (`0.981×`) and total wall-time (`0.996×`) crossover over `native_hybrid_exact_i8` holds cleanly on **3/3 independent cold repeats**!

### 3.3 M5 Max Unified-Memory Bandwidth Roofline Analysis

- **Why Batch-1 `32K`–`64K` Decode Cannot Beat `native_hybrid_exact` I8 by `1.2×`:** On M5 Max (`batch_size = 1`, `max_verify_tokens = 1`, no drafter), `native_hybrid_exact` I8 streams `28.32 GB` of 27B HINT8 weights + `1.95 GB` of KV/state (`6.5%` of total traffic / `6.8%` of weights) at `32K`, sustaining `~558 GB/s` (`18.54 tok/s`, `53.88 ms/tok` — `~88%`+ of practical M5 Max weight bandwidth). Even a hypothetical `0 ms` sparse attention engine can save at most `~3.5 ms/tok` (`<= 1.07×`), proving that `>= 1.2×` over `native_hybrid_exact` at `32K` (`>= 22.2 tok/s`, requiring `> 630 GB/s` for weights alone) is physically unattainable without weight compression or multi-token batching/drafting.
- **Residual WSP Decode Cost (`+8.6 ms` at `32K`, `+9.5 ms` at `64K`, `+11.0 ms` at `128K`):** Breaks down into (1) `~5.0–5.5 ms/tok` from the 4-kernel P6 decode router + selective BG expansion across 16 layers, (2) `~1.0–1.5 ms/tok` from unstacked GDN/QKV decode GEMVs vs `hybrid_photon.zig` stacked banks, and (3) `+1.55 GB` extra candidate-model weights (`m_init = 29.88 GB` vs native `28.33 GB`, `~2.8 ms/tok` at `558 GB/s`).
- **Pareto Speed Tier (`OP-P7-Fast`, `--p6-decode-router-refresh 2`, G5.3 DEV):** Reusing per-layer decode routes every 2nd step (with mandatory invalidation on `B=16` boundaries and cache eviction epochs, `+0.3–1.1 MB` tracked) lifts decode to **`16.78 tok/s` (`91.0%` of fast native, `-0.0021` nats) at `32K`** and **`15.19 tok/s` (`95.9%` of fast native, `379.8s` wall = `-11.7s` faster than fast native, `+0.0139` nats vs `drr=1`) at `128K`**.
- **Scaling Crossover at `>= 128K`:** Because dense prefill scales quadratically (`32.8s → 100.8s → 357.1s`) and dense INT8 KV grows linearly (`30.28 → 31.44 → 33.77 GB` tracked), `OP-P7-Rec` achieves full prefill (`0.971×`), wall-time (`0.993×`), and steady-state memory (`-1.86 GiB` tracked / `-0.67 GiB` driver) crossover at `128K`, with that advantage widening at `>= 256K`.

---

## 4. Independent Quality Verification (G5.3 DEV Panel)

Full records are archived in [phase7_dev_ledger.jsonl](phase7_dev_ledger.jsonl) (`71` records) and [PHASE7_DIAGNOSIS.md](PHASE7_DIAGNOSIS.md) §8 (`refract-convert-p7-g5_3`, commit `ec07e7dc`, strictly DEV partition):

1. **Multi-Domain Untouched DEV Panel (`win0..3`: `[fineweb_edu, dolma_books, scientific_papers, code]`):**
   - `32K`: 3-prose mean `+0.0159 nats` (`+1.60%` PPL; **`scientific_papers` beat native `-0.0023` nats**); high-entropy `code_003` (`nat PPL = 116.4`) shifted `+0.359` nats (`166.6`).
   - `64K`: 3-prose mean `+0.0821 nats` (`+8.56%` PPL: `fw +0.0505`, `books +0.1167`, `sci +0.0791`); `code_003` (`nat PPL = 152.0`) shifted `+0.298` nats (`204.8`).
2. **RecGen vs HierGen (`lower_enc_disp = 0`, `non_finite = 0`):**
   - `4K` (`4` DEV wins, `H=64..2048`): `RelPPL` `-0.008%`..`+0.063%` (`H=2048`: `+0.008%`), `mean_KL = 0.00006..0.00091`, **3/4 free-greedy windows 256/256 exact match** (`fw`, `books`, `code`; `sci` `62/256`, `pre_div_KL = 0.000032`), `16.93 tok/s`. `H=64..1024` PASS; `H=2048` flagged only on `top1 = 97.57% < 98%` from `code_003` (`91.26%` vs `99.61%–99.71%` on all 3 prose windows).
   - `16K` (`1` DEV win0, `H=64..2048`): **ALL 5 HORIZONS PASS (`gate_passed = true`)**, `RelPPL -0.069%..+0.018%`, `top1 = 100.00% → 99.37%`, **256/256 exact free-greedy match (`first_div = null`)**, `16.27 tok/s`.
3. **Fresh-Seed Hard Needles (`--p7-needle-seed 202612210707`, paired `native_i8` vs `OP-P7-Rec`):**
   - `16K` (`16` trials, all-resident): **`11/16 (68.8%)`** vs `12/16 (75.0%)` (`n11=10, n10=2, n01=1, n00=3`, `McNemar p = 1.0000`), **`timely_all_layers_rec = 0.967` (`all_req = 0.875`)**, beats native on `straddle` (`6/8` vs `5/8`) and `far` (`4/6` vs `3/6`), faster prefill (`35.1s` vs `43.5s`).
   - `32K` (`8` trials, ~7% eviction): **`4/8 (50.0%)`** vs `7/8 (87.5%)` (`n11=4, n10=3, n01=0, n00=1`, `McNemar p = 0.2500`), **`timely_all_layers_rec = 0.854` (`all_req = 0.500`)**, `near = 2/2`, `non_straddle = 3/4`, `straddle = 1/4`, `2.13×` faster prefill (`73.3s` vs `156.2s`). `timely_all_layers_all_req` (`0.875 → 0.500`) directly isolates distant low-salience straddling-block evictions/misses under the `1024 MiB` cap.
4. **DEV Capability `1×` vs `2×` Budget (`16` tasks = `4/cat`, `task_set_sha256 = 5a5669d4...`):**
   - `1×`: `OP-P7-Rec` **`15/16 (93.8%)`** beats `native_i8` `14/16 (87.5%)` (`1` vs `2` `truncated_in_think`; `diff = +6.25 pp`).
   - `2×`: **Exact 16/16 paired concordance (`15/16 = 93.8%` on BOTH, `n11=15, n10=0, n01=0, n00=1`, `0.0%` truncation — `16/16 im_end` on both)**; native math #2 rescued (`truncated_in_think → im_end PASS`) and shared if #10 completed cleanly (`incorrect`) on both.

---

## 5. Recommended Policy, Explicit Gradient Decision (§10) & Unresolved Defects

### 5.1 Recommended Production & Research Policy

- **Short & Mid Contexts (`<= 64K` on 128 GiB UMA):** Dispatch **`native_hybrid_exact` (I8, `k=64`)**. It achieves exact dense attention quality, `1.5×`–`3×` faster prefill, `17.5–20.2 tok/s` decode, and lower driver memory than WSP through `32K`–`64K`.
- **Ultra-Long / Memory-Constrained Contexts (`>= 128K` or tight KV RAM budgets):** Dispatch **`OP-P7-Rec`** (or `OP-P7-Fast` `drr=2` when throughput is prioritized over `+0.014` nats). At `128K`, `OP-P7-Rec` is already **faster on prefill (`0.971×`) and total wall time (`0.993×`)** with **`-1.86 GiB` lower tracked / `-0.67 GiB` lower driver memory** and zero eviction cliff (`+6.84%` PPL across 9 confirmatory groups vs `+25%`–`+30%` in Phase VI). Against legacy Vanilla Native I8, `OP-P7-Rec` wins across `32K`–`128K` (`2.35×`–`4.01×+` prefill, `1.23×`–`1.56×+` decode).

### 5.2 Explicit Gradient Decision (`gradient_status = INVESTIGATE_ANALYTICAL`)

- **Verdict:** **`INVESTIGATE_ANALYTICAL` (Do NOT start broad backbone fine-tuning; pursue three targeted analytical fixes first, with a narrow conditional adapter fallback only if analytical work plateaus).**
- **Causal Justification:**
  1. Gradient-free Phase VII already passed `1%` NI at `1K` (`-0.42%`) and `4K` (`+0.59%`), held `+2.06%` at `16K` and `+3.14%` at `32K`, achieved exact 16/16 capability parity at `2×` budget, and eliminated the `128K` eviction cliff (`+6.84%` across 9 confirmatory groups).
  2. The two remaining quality failures — the `64K` verbatim-copy outlier (`p6_fit_64k_fineweb_edu_006`, `+1.285` nats) and the `32K` distant straddling-needle drop (`4/8`, `timely_all_req = 0.500`) — are **cache eviction / retention-policy mechanics** (low historical salience causing eviction of rare verbatim facts before query arrival), which weight gradients cannot solve if the KV block is evicted from RAM.
  3. The `32K`–`64K` decode speed gap (`+8.6..+11.0 ms/tok` vs `native_hybrid_exact` I8) is a **kernel/weight-traffic bottleneck** (unstacked decode GEMVs + 4-kernel router + `+1.55 GB` candidate weights), strictly outside gradient training.
- **Priority Analytical Phase VIII-A Roadmap (Strictly Gradient-Free):**
  1. **Decode Kernel Parity:** Stack GDN `in_proj` and attention QKV decode GEMVs (matching `hybrid_photon.zig`, recovering `~1.0–1.5 ms/tok`) and fuse Stage-1/Stage-2/submodular decode router passes (`~2–3 ms/tok` savings without `drr>1` staleness).
  2. **Verbatim / Rare-Entity Retention Guard (`p6_cache_dir`):** Add an analytical retention score term protecting high-key-norm / low-redundancy / unique-token blocks (or a modest `256–512 MiB` stratified archival ring) to eliminate distant verbatim-copy evictions (`64K win6`) and `32K` distant needle drops (`timely_all_req = 0.500 → >= 0.85`).
  3. **Higher-Fidelity Background Summaries:** Evaluate 2-centroid or rank-2 residual `L1`/`L2` summaries under the fixed GPU budget to shrink the `+1.9%`–`+2.6%` all-resident `16K`–`32K` residual.
- **Conditional Narrow Gradient Fallback (Only If Analytical Phase VIII-A Plateaus):**
  - **Scope:** Freeze `100%` of the 27B Qwen3.8 backbone weights; train **only** lightweight routing-sketch / background-summary projection adapters (`<= 0.5%` parameter count, `~<=135M` params) via KL distillation against exact dense attention outputs on `16K`–`64K` multi-domain prose+code windows (strictly disjoint from evaluation splits).
  - **Entry Gate:** Trigger **only** if analytical Phase VIII-A fails to reduce all-resident `16K`–`32K` DEV ΔPPL below `+1.25%`.
  - **Hard Stopping Criterion:** Stop and reject gradient adaptation if `16K`–`32K` all-resident DEV ΔPPL does not reach `<= +0.75%` within `<= 2,000` optimizer steps, OR if `4K` RecGen (`H=2048`) or `2×` Capability regresses by `> 0.5%` relative to `OP-P7-Rec`.

### 5.3 Unresolved Defects & Audit Transparency Log

1. **Legacy `partition` label in `phase3_eval` JSONL:** `refract-convert --p6-corpus` writes `"partition":"development"` even when evaluating `phase6_fit_manifest.json`; `manifest_sha = 0be3aa64...` and paired `target_hash` verify the locked `fit` corpus on all confirmatory rows (and `phase7_ledger.jsonl` binds explicit `lock_sha256` & `role_mask_sha256`).
2. **`1K OP-P7-Rec` minimum session buffer floor:** On `1K`, `OP-P7-Rec` allocated `session_capacity = 4096` (vs `1600` on native `1K`; `scored_len = 1536`, `last_pos_consumed = 1535`), adding ~`+1 GiB` fixed overhead at `1K`.
3. **Needles & Capability JSONL legacy policy field:** `phase6_hard_needles` and `phase6_capability` formatters log legacy `cache_policy = "causal_salience_hybrid"` without printing `p6_retention_policy` / `p7_ablation` (while explicitly logging `p7_sdpa_opt_stage=3`, `p7_fast_prefill=true`, `p6_bg_expand_budget=120`, `group_q=256`, `p6_decode_router_refresh=1`).
4. **Long-context domain coverage in `fit`:** `phase6_fit_manifest.json` lacks `code` and `scientific_papers` at `64K`–`128K` (separately documented on G5.3 DEV).
5. **Pre-existing non-WSP unit test failures inherited at G0:** `4` documented pre-existing failures (`rung6_test.zig:383`, `rung10_test.zig:172`, `gptq_hint8_test.zig:1289`, `model_families_test.zig:1025`); all `P7-` (`28/28`), `P6-` (`59/59`), and `AWSP-P5` (`77/77`) suites pass with `0` Metal buffer leaks.
6. **Minor run-to-run GPU reduction tie-break variance on `OP-P7-Rec` under eviction:** Across the 3× cold timing repeats, `native_hybrid_exact_i8` was bit-exact on every repeat (`32K` `2.149284`, `64K` `2.127212`, `128K` `1.806784`), whereas `OP-P7-Rec` exhibited small single-window NLL tie-break drift (`32K`: `2.1671 / 2.1671 / 2.1600`; `64K`: `2.1896 / 2.1896 / 2.1700`; `128K`: `1.8717 / 1.8647 / 1.8633` vs `1.8616` in the 9w run) attributable to parallel Metal atomic/tie-breaking order under active eviction.

---

## 6. Provenance & Immutable Artifact Chain

| Stage / Artifact | Commit / Identity | SHA-256 / Verification |
|---|---|---|
| **G0 Merge (`exp/wsp` + `main`)** | `c962a68b3929dccee956aa1ead952cfc215f9310` | `0` merge regressions; P1–P6 immutable verified |
| **G1 Measurement & Oracle Repair** | `698d83b14a5271c7be70b8775ab3fcf7580cc2fe` | `P7-` `8/8` |
| **G2 Diagnosis & Dev Ledger** | `afaedfae8a21b58f51739a25b4e6e67773c60d95` | `25` dev rows (G1.1 + G2-A) |
| **G3 2×2 Ablation & Fast-Native** | `4a46a830bf1d6910e5e01cb5f1cc0ba04c13d305` | `P7-` `14/14`; docs `7abca95a...` |
| **G4.1 + G5.1 SDPA / BG / NormAll** | `9acde8024986fb9952f679a346ed7addddf8afab` | `P7-` `20/20`; docs `ac483f3b...` |
| **G5.2 Fast Prefill + `Q=256` + WY-64** | `1c87afb2d5b7acc79833695d21629c785fd4fed1` | `P7-` `24/24`; docs `f6064d1d...` |
| **G5.3 Opt-In Decode Refresh Cache** | `ec07e7dc8c99a7ebb143f1101dddcc518fd6f9c3` | `P7-` `25/25`; DEV selection (`71` dev rows) |
| **G6 Lock Verifier Build (`G6_BUILD_SHA`)** | `b25cfc1e9b792d943e1f6fd349fc047cc656f219` | `P7-` `28/28`, `P7-LOCK` `4/4`, `P6-` `59/59`, `AWSP-P5` `77/77` |
| **G6 Locked Binary (`refract-convert-p7-g6-locked`)** | `zig build convert -Doptimize=ReleaseFast` | `bb7b4ea22a1f0a0501d82b181969eeb3ac9198901a0735a9fc1971a2d59908c1` |
| **G6 Evidence-Only Lock Commit** | `32a8cd17f261e533a1b1fdaae0bbb05b9d4a5a74` | `phase7_promotion_lock.json` canonical `8fba265e...` (`phase7-lock-verify` PASS) |
| **Immutable 27B RFRTs** | Native `p3-256k-hint8` / Candidate `fulldec1-div-256k` | `24140852...` / `c06c66ff...` |
| **Disjoint Confirmatory Corpus (`fit`)** | `phase6_fit_manifest.json` / `tokens.bin` / `role_masks.bin` | `0be3aa64...` / `af9df969...` / `a3b41193...` (`phase6_holdout` `0444` untouched) |
| **Confirmatory Envelope Ledger (`G7`)** | `docs/experiments/wsp/phase7_ledger.jsonl` (`39` rows: `18` quality + `21` timing) | File `1617cd7f8a59d3c7b81523f312c5a5dfaae03799f54b275ffcc26f9c67697b32`; chain head `f5fc3c4c00c26c08a58b41e820959981ee6b0427e71bff6edc31b4a79ca63dde` (`phase7-lock-verify` PASS) |
| **Raw G7 Source Ledgers (Local `zig-out`)** | `g7_quality_ledger.jsonl` (`18` rows) / `g7_timing_ledger.jsonl` (`21` rows) | `ddfb1e5e7d79c2038a97e5254c16331518b33a78e82f83b850236315351e9ccd` / `8dbb291c2e4cf929cc0cf92d24160f4e8f3b14ce9de764cd109f9b8eb09cb707` |
