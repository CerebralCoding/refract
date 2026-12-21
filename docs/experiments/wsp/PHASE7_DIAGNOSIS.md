# REFRACT — Phase VII Gate G2 Causal Diagnosis (`16K` / `32K` / `64K` DEV)

- **Branch / Binary:** `exp/wsp-phase7` commit `698d83b14a5271c7be70b8775ab3fcf7580cc2fe`, pinned ReleaseFast binary `refract-convert-p7-g1` (SHA-256 `66f0cdb3f74197ec151372036114d962ed98e8b7351439c5bd04bc8b1672356e`)
- **Data Scope:** Strictly **DEV partition only** (`phase6_dev_manifest.json`, SHA-256 `a92e3c74077ff28e60f78ab57ca746786c8f9c6926da861f6a1fb97338681312`); zero holdout access.
- **Machine-Readable Ledger:** [phase7_dev_ledger.jsonl](phase7_dev_ledger.jsonl) (`53` records: `6` G1.1 + `19` G2-A + `12` G3 + `8` G4.1/G5.1 + `8` G5.2).
- **Executive Verdict:** The `32K`–`128K` Phase VI perplexity cliff is **causally proven to be driven by Stage-1 shortlist eviction saturation starving Stage-2 exact-block delivery**—previously invisible because `ckv_misses = 0`, `sel_ev = 0`, and `bg_ovf = 0` masked eviction drops. Under 50% cache capacity (`32K @ 512 MiB`), **91.02% of decode Stage-1 shortlist entries are evicted**, exhausting 100% of remaining resident slots and collapsing exact delivery to **`11.47 / 32` blocks/step**. At `64K`, expanding `cap` from `1024 MiB` to `2048 MiB` recovers **`-0.0331 nats` (`47.6%` of the entire 64K gap)**, leaving a **`+0.0365`–`+0.0377 nats` (`+3.7%`–`+3.8%` PPL)** all-resident residual attributable to `K=32` + single-mean `hier_adaptive` background approximation.

---

## 1. `16K` All-Resident Positive Control (`p6_dev_16k_fineweb_edu_000`, `cap = 1024 MiB`)

At `16K` (`prompt_len = 16,384`, `cont_len = 512`, `1024 MiB` cap = `2,016` slots > `1,056` blocks), 100% of historical blocks remain resident. This validates the repaired G1 oracle harness, checked per-window counters, and per-layer trace replay:

| Cell | Trajectory Mode | Pooled NLL | PPL | Δ vs Prior / Ref (nats) | Key Telemetry |
|---|---|---:|---:|---:|---|
| **`N`** (Native `i8`, `chunk=1024`) | Native dense | `2.159188` | `8.6641` | `0.000000` (ref) | `prefill=43.6s`, `15.30 tok/s`, `phys=27.63 GiB` |
| **`DD`** (Dense candidate) | Closed-loop | `2.163070` | `8.6978` | `L(DD)-L(N) = +0.003882` | `mass@K_cond=0.5366`, `prefix=0.0114`, `local=0.5171` |
| **`FD`** (Routed prefill → dense dec) | Closed-loop | `2.159947` | `8.6707` | `L(FD)-L(DD) = -0.003123` | `sl=1,899,520/1,899,520` (`100%` res), `sel=499,456` |
| **`FI_exact`** (Live trace + FP32 KV) | Open-loop replay | `2.165410` | `8.7182` | `L(FI_ex)-L(FD) = +0.005463` | Exact FP32 KV + `hier_adaptive` BG |
| **`FI_int8_allhit`** (Fail-closed INT8) | Open-loop replay | `2.165852` | `8.7220` | `L(FI_i8)-L(FI_ex) = +0.000442` | `hits=761,088`, `misses=0` (pure INT8 error = `0.00044` nats) |
| **`FC_open_loop`** (Layer trace replay) | Open-loop replay | `2.165852` | `8.7220` | `L(FC_op)-L(FI_i8) = 0.000000` | **Bit-exact** with `FI_int8_allhit` |
| **`FC_closed_loop`** (`OP-P6-Bal`) | Closed-loop | `2.165955` | `8.7229` | `L(FC_cl)-L(FC_op) = +0.000103` | `sl=2,946,048/2,946,048` (`100%`), `sel=761,088`, `ovf=0`; total `L(R)-L(N) = +0.006767` (`+0.68%` PPL) |

- **Findings:** (1) Per-layer `RecordedLayerBlockTrace` replay reproduces `FC_closed_loop` to `0.000103` nats (`FC_open_loop == FI_int8_allhit` bit-exact); (2) pure INT8 KV representation error is tiny (`+0.000442` nats); (3) all-resident `16K` telemetry shows 100.0% shortlist residency, 100.0% K=32 delivery, and zero overflow drops.

---

## 2. `32K` Capacity Boundary & Forced-Eviction Decomposition (`p6_dev_32k_fineweb_edu_000`)

`32K` (`prompt_len = 32,768`, `cont_len = 512`, `33,280` scored tokens) crosses `1024 MiB` (`2,016` blocks = `32,256` tokens) slightly, while `cap = 512 MiB` (`~1,008` blocks) forces ~50% eviction directly mirroring `64K @ 1024 MiB`.

### 2.1 Capacity Sweep (`FC_closed_loop` vs Native `i8` `2.319701` / `10.1726` PPL)

| `cap` (MiB) | Pooled NLL | PPL | Δ vs `2048` (nats) | Δ vs `N` (nats / %) | Shortlist Resident / Total | Exact Delivered / Budget | `misses / ev / ovf` |
|---:|---:|---:|---:|---:|---:|---:|---|
| **`2048`** (all-res) | `2.346454` | `10.4485` | `0.000000` | `+0.026753` (`+2.71%`) | `5,043,200 / 5,043,200` (`100.0%`) | `1,285,376` (`100.0%`) | `0 / 0 / 0` |
| **`1024`** (boundary) | `2.351821` | `10.5047` | `+0.005367` | `+0.032120` (`+3.26%`) | `4,689,465 / 5,043,200` (`92.99%`) | `1,285,376` (`100.0%`) | `0 / 0 / 0` |
| **`512`** (50% evict) | `2.365648` | `10.6509` | **`+0.019194`** (`+1.94%`) | `+0.045947` (`+4.70%`) | `2,287,952 / 5,043,200` (**`45.37%`**) | `815,795` (**`63.47%`**) | **`0 / 0 / 0`** |

### 2.2 Smoking-Gun Decode Starvation & Replay Decomposition at `32K @ 512 MiB`

| Cell (`32K @ 512 MiB`) | Pooled NLL | PPL | Δ vs `FC_closed_loop` (nats) | Key Proof |
|---|---:|---:|---:|---|
| **`FD`** (routed prefill → dense dec) | `2.328312` | `10.2606` | `-0.037336` (`+0.008611` vs `N`) | Prefill `sl = 2,194,009 / 3,996,672` (`54.90%` res), `sel = 721,852` |
| **`FC_closed_loop`** (live routed) | `2.365648` | `10.6509` | `0.000000` | **Decode alone (`FC - FD`):** `sl_dec = 93,943 / 1,046,528` (**`91.02%` EVICTED**), `sel_dec = 93,943 / 93,943` (**`100.0%` resident exhaustion**) → **`11.47 / 32` blocks/step (`35.8%` of K=32)** |
| **`FC_open_loop`** (trace replay) | `2.365491` | `10.6493` | `-0.000157` | `hits = 810,016`, `misses = 5,779`, `demote = 5,779` — confirms replay parity under heavy eviction |
| **`FI_int8_allhit`** (fail-closed) | `2.366138` | `10.6562` | **`+0.000490`** | `hits = 815,795`, `misses = 0` — proves **0% of the `+0.0192` nat cliff is post-selection misses; 100% is eviction-starved routing/selection** |
| **`FBG_none`** (background off) | `2.675329` | `14.5171` | **`+0.309681` (`+36.2%` PPL)** | Proves heavy reliance on `hier_adaptive` background tree when exact delivery is starved |

---

## 3. `64K` Capacity-Exceeded Cliff Sentinel (`p6_dev_64k_fineweb_edu_000`)

Comparing deployed `OP-P6-Bal` (`1024 MiB`) against `2048 MiB` and all-resident `4096 MiB` on `p6_dev_64k_fineweb_edu_000` (`prompt_len = 65,536`, `cont_len = 512`; Native `i8` `N = 1.623042` / `5.0685` PPL, `prefill = 597.4s`, `9.224 tok/s`, `phys = 29.16 GiB`):

| `cap` (MiB) | Pooled NLL | PPL | Δ vs `N` (nats / %) | Recovery vs `1024` (nats / share of gap) | Shortlist Resident / Total | Exact Delivered / Budget | `misses / ev / ovf` |
|---:|---:|---:|---:|---:|---:|---:|---|
| **`1024`** (deployed) | `1.692560` | `5.4334` | `+0.069518` (`+7.20%`) | baseline | `4,477,308 / 9,237,504` (**`48.47%`**) | `1,420,431 / 2,333,952` (**`60.86%`**) | **`0 / 0 / 0`** |
| **`2048`** | `1.659502` | `5.2567` | `+0.036460` (`+3.71%`) | **`-0.033058`** (**`47.6%`** of gap) | `8,724,371 / 9,237,504` (`94.45%`) | `2,333,952` (`100.0%`) | `0 / 0 / 0` |
| **`4096`** (all-res) | `1.660743` | `5.2632` | `+0.037701` (`+3.84%`) | **`-0.031817`** (**`45.8%`** of gap) | `9,237,504 / 9,237,504` (`100.0%`) | `2,333,952` (`100.0%`) | `0 / 0 / 0` |

---

## 4. Section 4 Decision-Rule Attribution & Gate Sequencing

The G2-A evidence cleanly separates the `32K`–`128K` failure into three ordered, non-overlapping engineering targets:

1. **Primary Failure (Gate G3 — Routing & Retention under Fixed `1024 MiB` Cap):**
   - **Evidence:** Moving `cap` moves the cliff at both `32K` (`+0.0192` nats at `512` vs `2048 MiB`) and `64K` (`+0.0318`–`+0.0331` nats = **`45.8%`–`47.6%` of total 64K loss**). Under 50% capacity, **91.02% of decode Stage-1 shortlist slots are evicted**, collapsing exact delivery to `11.47/32` blocks/step while `FI_int8_allhit` confirms **0% post-selection miss loss**. Meanwhile, Phase VI cache salience fed only layer 63's selections into `p6_cache_dir`.
   - **Action:** Run the G3 2×2 ablation (`R00`/`R01`/`R10`/`R11`: resident shortlist backfill + resident-only Stage-2 softmax normalization, plus resident-only sticky) and equal-byte retention comparison (`causal_salience_hybrid` vs `recency_only`, `age_stratified`, `normalized_all_layer_salience`).
2. **Secondary Residual (Gate G4 — Background Summary Tree Fidelity):**
   - **Evidence:** Even at all-resident `64K @ 4096 MiB` (`100%` shortlist residency, `100%` K=32 delivery), **`+0.0365`–`+0.0377` nats (`+3.7%`–`+3.8%` PPL)** remains vs Native `i8`, and removing `hier_adaptive` background (`FBG_none` at `32K`) blows up PPL by **`+36.2%` (`+0.3097` nats)**.
   - **Action:** After G3 closes the eviction cliff, evaluate variance-ranked selective child expansion of coarse `L1`/`L2` parents under an enforced GPU entry budget (G4.1).
3. **Throughput Gap (Gate G5 — SDPA Kernel & Prefill Speedup):**
   - **Evidence:** G1.1 established that `main`'s specialized `Qwen38HybridPhotonSession` exact dense reaches `1593.2 tok/s` prefill (`8.03×` vs `OP-P6-Bal`) and `19.73 tok/s` decode (`+19.6%` vs `OP-P6-Bal`) with `128/128` greedy parity.
   - **Action:** Port single-`exp2`, K/V load overlap, and GQA-6 KV reuse into WSP decode/prefill SDPA kernels (G5.1) alongside per-stage prefill profiling.

---

## 5. Gate G3: 2×2 Eviction-Routing Ablation, Equal-Byte Retention & Fast-Native Comparator

Executed strictly on **DEV** (`refract-convert-p7-g3`, SHA-256 `79d0b9a7bf8467084ff20d960cc06b397db8db6a2626302d06aade7aa32c9804`, commit `4a46a830bf1d6910e5e01cb5f1cc0ba04c13d305`; `12` records appended to [phase7_dev_ledger.jsonl](phase7_dev_ledger.jsonl)).

### 5.1 Step 1 — 2×2 Super-Additive Routing Ablation (`32K @ 512 MiB`, `p6_dev_32k_fineweb_edu_000`)

All 5 arms ran at bit-identical GPU driver allocation (`driver_bytes = 31,069,323,264 B` = `28.94 GiB`; `m_peak ≈ 32.31 GiB`). Reference baselines on the exact same window: Vanilla Native `i8` = `2.319701` (`10.1726` PPL), all-resident `2048 MiB R00` = `2.346454` (`10.4485` PPL):

| Arm (`32K @ 512 MiB`) | Axis A (Backfill) | Axis B (Res-Norm) | Sticky Res-Only | Pooled NLL | PPL | Δ vs `R00` (nats / %) | `sl_res / sl_tot` | Exact Delivered / Budget | Prefill / Decode / Wall |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **`R00`** (control) | `false` | `false` | `false` | `2.365648` | `10.6509` | `0.000000` (bit-exact G2-A) | `2,287,952 / 5,043,200` | `815,795` (`63.5%`) | `171.8s` / `16.22 tok/s` / `203.8s` |
| **`R01`** | `false` | `true` | `false` | `2.367486` | `10.6705` | `+0.001838` (`+0.18%`) | `2,283,662 / 5,043,200` | `810,977` (`63.1%`) | `172.0s` / `16.42 tok/s` / `203.8s` |
| **`R10`** | `true` | `false` | `false` | `2.356431` | `10.5532` | `-0.009217` (`-0.92%`) | `5,043,200 / 7,787,206` | `1,285,376` (**`100%`**) | `177.9s` / `15.29 tok/s` / `212.4s` |
| **`R11` (WINNER)** | **`true`** | **`true`** | **`false`** | **`2.338852`** | **`10.3693`** | **`-0.026796` (`-2.64%`)** | `5,043,200 / 7,792,969` | `1,285,376` (**`100%`**) | `178.6s` / `15.14 tok/s` / `213.2s` |
| `R11 + sticky_res` | `true` | `true` | `true` | `2.342989` | `10.4123` | `-0.022659` (`-2.24%`) | `5,043,200 / 5,116,838` | `1,285,376` (`100%`) | `177.5s` / `15.33 tok/s` / `211.3s` |

- **Super-Additive Interaction:** Axis B alone (`R01`) degrades slightly (`+0.0018` nats) because Stage-1 shortlist remains starved (`63.1%` K=32); Axis A alone (`R10`) restores `100%` K=32 (`-0.0092` nats), but evicted blocks still steal Stage-2 softmax mass. Combining both (**`R11`**) yields **`-0.0268 nats` (`-2.64%` PPL)** — a **`-0.0194 nats` super-additive interaction** that **beats even all-resident `2048 MiB R00` (`2.346454`) by `-0.0076 nats` at zero extra memory!** Restricting sticky updates (`sticky_resident_only`) regressed by `+0.0041` nats vs `R11`.

### 5.2 Step 2 — Equal-Byte Retention Policies (`32K @ 512 MiB`, `R11`, `driver = 31,069,323,264 B`)

| Retention Policy | Pooled NLL | PPL | Δ vs `hybrid` (nats) | Prefill / Decode / Wall | Notes |
|---|---:|---:|---:|---|---|
| **`causal_salience_hybrid`** | **`2.338852`** | **`10.3693`** | `0.000000` | `178.6s` / `15.14 tok/s` / `213.2s` | Best among working G3-binary policies |
| `age_stratified` | `2.340821` | `10.3898` | `+0.001969` | `178.0s` / `15.22 tok/s` / `212.1s` | Slight loss vs salience-guided retention |
| `recency_only` | `2.342128` | `10.4034` | `+0.003276` | `178.0s` / `15.17 tok/s` / `212.6s` | Worst among working policies |
| `normalized_all_layer` | *(error)* | — | — | failed at `43s` | Hit `error.NonCausalStep` at `photon_runtime.zig:14735` (`sal_step` set to `span_end - 1` before `ingestBlock`); fixed (`sal_step = max(current_step, span_start)`) and verified statically with `Q_tile=64` regression test for the next build. |

### 5.3 Step 3 — All-Resident Coincidence, Fast-Native Comparator & `32K`/`64K @ 1024 MiB` Scaling

| Suite (`win0`) | Arm / Comparator | Pooled NLL | PPL | Δ vs Fast-Native (nats / %) | Prefill (`ms`) | Decode (`tok/s`) | Wall (`s`) | `m_peak` / `phys` (`GiB`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`16K`** | `R11 @ 1024 MiB` | **`2.165955`** | **`8.7229`** | `0.000000` vs `R00` (**bit-exact**) | `86,940.5` | `15.836` | `119.7` | `31.71` / `29.06` |
| **`32K`** | `native_hybrid_exact` (`i8`, `k=64`, `v=1`) | `2.320247` | `10.1782` | `0.000000` (`+0.0005` vs Vanilla `i8`) | **`33,041.2`** | **`18.438`** | **`62.8`** | `29.44` / `28.37` |
| **`32K`** | **`R11 @ 1024 MiB`** (`hybrid`) | **`2.343450`** | **`10.4171`** | `+0.023203` (**`+2.35%`**; beats `R00@2048`!) | `176,578.5` (`0.19×`) | `15.069` (`0.82×`) | `211.4` | `32.81` / `29.76` |
| **`64K`** | `native_hybrid_exact` (`i8`, `k=64`, `v=1`) | `1.620978` | `5.0580` | `0.000000` (`-0.0021` vs Vanilla `i8`) | **`101,021.6`** | **`17.418`** | **`131.9`** | `31.59` / `29.45` |
| **`64K`** | **`R11 @ 1024 MiB`** (`hybrid`) | **`1.687556`** | **`5.4062`** | `+0.066578` (`+6.88%`; `-0.0050` vs `R00@1024`) | `368,095.9` (`0.27×`) | `13.828` (`0.79×`) | `405.9` | `33.91` / `30.21` |

- **All-Resident Coincidence Verified:** At `16K @ 1024 MiB`, `R11` matches `R00` bit-for-bit (`2.165955`, `sl=2,946,048/2,946,048`, `sel=761,088/761,088`).
- **Fast-Native Reality Check:** `main`'s `native_hybrid_exact` (`Qwen38HybridPhotonSession` GQA-6/NAX, batch-1, `max_verify=1`) matches Vanilla `i8` PPL (`+0.0005` / `-0.0021` nats) while running **4.72×–5.91× faster on prefill** (`33.04s` at `32K`, `101.02s` at `64K`) and **+47.5%–+88.9% faster on decode** (`18.44` / `17.42 tok/s`), overtaking WSP on both prefill (`3.64×`–`5.34×`) and decode (`+22.4%`–`+26.0%`) at `32K`–`64K`!
- **Next-Gate Implications (G3b → G4.1 → G5.1):** At `64K @ 1024 MiB`, `R11` restored `100%` K=32 delivery (`2,333,952`) and improved NLL by `-0.0050` nats (`5.4062` vs `5.4334`), leaving `-0.0281` nats vs `2048 MiB` (`1.659502`) because layer-63-only `causal_salience_hybrid` evicted blocks critical to layers `0..59`. Testing fixed `normalized_all_layer` retention alongside **G4.1** selective BG child expansion and **G5.1** GQA-6 single-`exp2` SDPA kernels directly targets both the remaining quality gap and the throughput gap vs `native_hybrid_exact`.

---

## 6. Gate G4.1 & G5.1: All-Layer Salience, Staged SDPA, 8-Bucket Prefill Profile & Selective Background Expansion

Executed strictly on **DEV** (`refract-convert-p7-g5`, SHA-256 `04aa3ffa477d0532d37529f545c137341695339d043842e15e98bec5eddb34fe`, commit `9acde8024986fb9952f679a346ed7addddf8afab`; `8` Stage A + Stage B records appended to [phase7_dev_ledger.jsonl](phase7_dev_ledger.jsonl)).

### 6.1 Stage A (`32K` win0) — Fixed `normalized_all_layer`, Staged SDPA Parity & 8-Bucket Prefill Breakdown

- **A1 (`32K @ 512 MiB`, `R11 + normalized_all_layer_salience`, `sdpa=0`):** **`2.338035` / `10.3609` PPL** — beats `R11 + causal_salience_hybrid` (`2.338852`, `-0.000817` nats), `R00 @ 512 MiB` (`2.365648`, `-0.027613` nats), and all-resident `R00 @ 2048 MiB` (`2.346454`, `-0.008419` nats) at equal bytes (`driver = 31.07 GB`, `prefill = 177.8s`, `decode = 15.21 tok/s`, `wall = 211.9s`).
- **A2 (`32K @ 1024 MiB`, `R11 + hybrid`, `sdpa = 1 / 2 / 3`):** All three SDPA optimization stages (`1`=single `exp2`, `2`=+K/V overlap, `3`=+GQA-6 KV sharing) produced **bit-exact identical NLL/PPL (`2.340027` / `10.3815`)** and identical routing/bg counts (`avg_bg_nodes = 235.31`, `ckv_hits = 1,285,376`), trimming prefill from `179.17s → 177.40s → 171.97s` (`-7.20s`) and lifting decode from `15.10 → 15.34 → 15.34 tok/s`.
- **A3 (`32K @ 1024 MiB`, `sdpa=3`, 8-Bucket GPU Prefill Profile; `prefill_gpu_kernel_ms = 171,212.0 ms`, `NLL = 2.340027`):**

| Prefill Bucket (`32K`, `Q_tile=64`, `sdpa=3`) | GPU Time (`ms`) | Share of Kernel Time | Attribution |
|---|---:|---:|---|
| `gdn_layers` | `103,434.0` | `60.4%` | Dense linear projections & GDN recurrences |
| `lower_enc_proj` | `30,363.3` | `17.7%` | Lower-encoder dense projections |
| `enc_roll` (encoder rollover / residual dense prefill) | `12,908.2` | `7.5%` | Encoder rollover dense projections |
| **Subtotal: Dense-Linear Amplification** | **`146,705.6`** | **`85.7%`** | **Primary prefill bottleneck (`Q_tile=64` small-M matmul + redundant lower-encoder passes → targets G5.2 W8A8-PC + larger `Q_tile`)** |
| `p6_submod_select_bg_emit` | `9,998.5` | `5.8%` | GPU submodular selector & BG emit |
| `p6_sdpa_frontier` | `9,042.2` | `5.3%` | Frontier SDPA (already Stage-3 GQA-6) |
| `p6_stage1_extrema_shortlist` | `3,907.8` | `2.3%` | Stage-1 extrema & shortlist |
| `p6_stage2_score` | `1,438.6` | `0.8%` | Stage-2 resident INT8 scoring |
| `cache_dir_blits_sync` + `block_commit_summary_quant` | `448.9` | `0.3%` | Cache metadata & summary updates |

### 6.2 Stage B (`64K @ 1024 MiB`, win0) — `normalized_all_layer` & G4.1 Selective Background U-Curve

All three Stage B arms ran at **zero extra GPU memory** (`tracked = 30.805 GB`, `driver = 32.084 GB`, `ckv_hits = 2,333,952 / 2,333,952` [`100%` K=32], `bg_ovf = 0`) on `p6_dev_64k_fineweb_edu_000` (`native_hybrid_exact` = `1.620978 / 5.0580`, `R00@2048MiB` = `1.659502 / 5.2567`, `R00@1024MiB` = `1.692560 / 5.4334`, G3 `R11+hybrid@1024MiB` = `1.687556 / 5.4062`):

| Arm (`64K @ 1024 MiB`, `R11 + normall + sdpa=3`) | `bg_expand_budget` | Pooled NLL | PPL | Δ vs `R00@1024` (nats / %) | Share of `1024→2048` Cliff Recovered | `avg_bg_nodes` | Prefill / Decode / Wall |
|---|---:|---:|---:|---:|---:|---:|---|
| **B1** (`normall`, `budget=0`) | `0` | `1.683490` | `5.3843` | `-0.009070` (`-0.90%`) | `27.4%` (`-0.0041` vs `hybrid`) | `293.00` | `359.6s` / `14.00 tok/s` / `396.6s` |
| **B2a (`budget=120`, WINNER)** | **`120`** | **`1.676432`** | **`5.3464`** | **`-0.016128` (`-1.60%`)** | **`48.8%`** (at `0 B` extra!) | `404.65` | `364.9s` / `13.65 tok/s` / `402.9s` |
| **B2b** (`budget=240`) | `240` | `1.685083` | `5.3929` | `-0.007477` (`-0.74%`) | `22.6%` (`+0.0087` reg. vs `120`) | `513.09` | `370.1s` / `13.34 tok/s` / `409.0s` |

- **Stacking Summary at `64K @ 1024 MiB` (Zero Extra Bytes):** `R00` (`1.692560`) → `R11+hybrid` (`1.687556`, `-0.0050`) → `R11+normall` (`1.683490`, `-0.0091`) → **`R11+normall+bg120` (`1.676432`, `-0.0161 nats` = `48.8%` of the entire `1024→2048 MiB` eviction cliff recovered at zero extra memory!)**.
- **G4.1 U-Curve & G5.2 Motivation:** Expanding beyond `budget=120` to `240` (`513.1` nodes) regresses by `+0.0087` nats, locating the selective-expansion sweet spot around `budget ≈ 64–120`. Meanwhile, A3's 8-bucket profile proved **85.7%** of prefill kernel time is dense-linear projection amplification (`gdn_layers` + `lower_enc_proj` + `enc_roll`), directly motivating **G5.2** (`--p7-fast-prefill` W8A8-PC + larger `Q_tile`) before running `128K` and multi-window dev sweeps.

---

## 7. Gate G5.2: Fast Prefill Acceleration, `128K` Breakthrough, Strict-Causality Audit & M5 Max Bandwidth Roofline

Executed strictly on **DEV** (`refract-convert-p7-g5_2`, SHA-256 `51b0465e26572def34e55d655aef160a030216b1621eaba5e863901a9cbb4422`, commit `1c87afb2d5b7acc79833695d21629c785fd4fed1`; `8` Part 1 + Part 2 records appended to [phase7_dev_ledger.jsonl](phase7_dev_ledger.jsonl)). G5.2 fuses `[pref_in; tok_in]` W8A8-PC prefill projections, enables `Q_tile ∈ {256, 512}` (with `Q_route = 16`), upgrades GDN prefill to WY-64, and moves submodular top-K + cursor BG emission into FP16 threadgroup SRAM.

### 7.1 Part 1 — `32K` & `64K @ 1024 MiB` Speed & Parity (`win0`, `R11 + normall + sdpa=3 + --p7-fast-prefill`)

| Suite (`win0`) | Arm (`cap = 1024 MiB`) | Pooled NLL | PPL | Δ vs Fast-Native (nats / %) | Prefill (`s`, speedup vs `Q=64`) | Decode (`tok/s` / `p50 ms`) | Wall (`s`) | `m_peak` / `driver` (`GB`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`32K`** | `native_hybrid_exact` (`i8`, `k=64`) | `2.320247` | `10.1782` | ref | `33.04s` | `18.44` / `53.97` | `62.81s` | `31.62` / `30.29` |
| **`32K`** | **`P1a` (`Q=256`, `bg=0`, BEST)** | **`2.325478`** | **`10.2316`** | **`+0.005231` (`+0.52%`)** | **`64.19s` (`2.68×`)** | **`15.76` / `60.80`** | `97.12s` | `35.64` / `31.64` |
| **`32K`** | `P1b` (`Q=256`, `bg=120`) | `2.326631` | `10.2434` | `+0.006384` (`+0.64%`) | `66.36s` (`2.59×`) | `15.39` / `62.32` | `100.04s` | `35.64` / `31.64` |
| **`32K`** | `P1c` (`Q=512`, `bg=0`) | `2.332960` | `10.3084` | `+0.012713` (`+1.28%`) | `62.67s` (`2.74×`) | `15.76` / `60.85` | `95.60s` | `36.09` / `31.67` |
| **`32K`** | `P1d` (`Q=256`, `bg=0`, `--router-refresh 2`) | `2.325478` | `10.2316` | **bit-exact** w/ `P1a` | `64.20s` | `15.75` / `60.80` | `97.15s` | `35.64` / `31.64` |
| **`64K`** | `native_hybrid_exact` (`i8`, `k=64`) | `1.620978` | `5.0580` | ref | `101.02s` | `17.42` / `57.23` | `131.87s` | `33.92` / `31.45` |
| **`64K`** | **`P1e` (`Q=256`, `bg=120`)** | **`1.671431`** | **`5.3198`** | `+0.050453` (`+5.18%`; **`-0.0211` vs `R00@1024` = `63.9%` cliff recovery**) | **`148.69s` (`2.45×`, `1.47×` of fast-nat)** | **`14.40` / `66.75`** | `184.68s` | `36.82` / `32.11` |

- `Q_tile = 256` delivers `2.45×`–`2.68×` prefill speedup over `Q_tile = 64` (`172.0s → 64.2s` at `32K`; `364.9s → 148.7s` at `64K`, **`4.02×` faster than Vanilla Native `597.4s`**) while cutting decode latency `-2.0 ms` at `32K` (`62.8 → 60.8 ms`) and `-4.2 ms` at `64K` (`71.0 → 66.7 ms`).
- `P1d` confirmed that `p6_g2b_ckv_i8` ignored legacy `router_refresh_interval` during decode in `1c87afb2` (bit-exact with `P1a`), motivating the dedicated opt-in `--p6-decode-router-refresh` per-layer route cache.

### 7.2 Part 2 — `128K` DEV Sentinel Breakthrough (`p6_dev_128k_fineweb_edu_000`)

| Arm (`128K`, `prompt=131,072`, `cont=512`) | Pooled NLL | PPL | Δ vs Fast-Native (nats / %) | `sl_res / sl_tot` | `sel / full_K` | Prefill (`s`, ratio) | Decode (`tok/s` / `p50 ms`) | Wall (`s`, ratio) | Tracked / Driver / Peak (`GB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P2a` `native_hybrid_exact` (`i8`, `k=64`)** | `1.544685` | `4.6865` | ref | — | exact | `357.53s` (`1.00×`) | `15.84` / `62.85` | `391.48s` (`1.00×`) | `33.77` / `33.78` / `38.57` |
| **`P2b` `R00 @ 1024 MiB` (`Q=256`, `bg=0`)** | `1.765999` | `5.8474` | `+0.221314` (`+24.77%`) | `4.71M / 17.63M` (**`26.7%`**) | `1.62M / 4.43M` (**`36.5%`**) | **`292.71s` (`0.82×`)** | `14.35` / `67.38` | `330.27s` (`0.84×`) | `31.78` / `33.06` / `39.16` |
| **`P2c` P7 Winner `@ 1024 MiB`** (`R11+normall+sdpa=3+bg=120+fast+Q=256`) | **`1.572306`** | **`4.8177`** | **`+0.027621` (`+2.80%`!)** | `17.63M / 30.42M` (**`100%` L=128 filled**) | `4.43M / 4.43M` (**`100.0%` K=32**) | **`346.86s` (`0.97×` — FASTER!)** | `13.15` / `73.43` (`0.83×`) | **`386.53s` (`0.99×` — FASTER!)** | **`31.78` / `33.06` / `39.16` (`-1.99 GB` trk, `-0.72 GB` drv vs fast-nat; `0 B` extra vs `R00`)** |

- **87.52% 128K Cliff Recovery at Zero Extra Bytes:** P7 Winner eliminates **`-0.193693 nats` (`-17.61%` PPL, `5.8474 → 4.8177`)** vs `R00 @ 1024 MiB` — recovering **`87.52%`** of the entire `128K` gap to `native_hybrid_exact` at bit-identical `tracked_bytes` (`31,778,012,020 B`) and `driver_bytes` (`33,056,964,608 B`) with `bg_overflow_drops = 0` (`avg_bg_nodes = 423.50`).
- **Simultaneous Speed & Memory Crossover at `128K`:** At `128K`, P7 Winner surpasses `native_hybrid_exact` on **prefill (`346.86s` vs `357.53s`, `0.970×`)**, **end-to-end wall time (`386.53s` vs `391.48s`, `0.987×`)**, and **steady-state GPU memory (`-1.99 GB` tracked, `-0.72 GB` driver)**.

### 7.3 Independent Strict-Causality & `Q_tile` Shift Audit (`verifier` Read-Only Inspection)

Independent code and ledger inspection across `src/metal/photon_runtime.zig`, `kernels/{photon_int8,qwen38_gdn,photon_ops}.metal`, and `g4_g5`/`g5_2` ledgers verified:

1. **100% Strictly Causal — Zero Future-Token Leakage:**
   - **W8A8-PC quantization:** strictly 1 threadgroup per row (`inv_rms` and `row_amax` per row; zero cross-row mixing across `[pref_in; tok_in]`).
   - **Fused GDN (`encodeGdnFusedPrefTokLayer`):** prefix rows `[0..pref_rows)` run stateless chunked GDN with per-chunk zero-reset barrier; token rows `[pref_rows..combined_rows)` run strictly causal conv + WY-64 recurrence.
   - **SWA ring & SDPA:** `swa_ring_cap = max(W+1, W+B+Q_tile)` (`784` at `Q=256`, `1,040` at `Q=512`) prevents ring overwrite; every sub-group anchor satisfies `sub_h <= span_start - 16`, confirmed by bit-exact `p6_eligible_blocks_sum` (`49,107,216` at `32K`, `165,450,000` at `64K`) across all `Q_tile` values; SDPA masks `local_keys = p - h + 1`.
   - **Lower-encoder `cond_l1` & cache timing:** `cond_l1` is computed at `c_1=4, c_2=16` before the `Q_tile` loop; `p6_xlayer_tile_base` snapshots strictly `< span_start`; `p6_cache_dir` ingestion and salience updates run strictly after tile completion (affecting only future tiles `>= span_end`).
2. **Causal Explanation of `-0.0145` (`32K Q=64→256`), `+0.0075` (`32K Q=256→512`), and `-0.0050` (`64K Q=64→256`) Shifts:**
   - (a) `32K Q=64` (`2.340027`) used `causal_salience_hybrid` whereas `Q=256/512` used `normalized_all_layer_salience`;
   - (b) Tile-granularity cadence of `p6_xlayer_tile_base` writeback and `recordAllLayerNormalizedSalience` (once per `Q_tile` before batch-ingesting `Q_tile/16` blocks) alters which marginal blocks remain resident under eviction — directly proven in `Q=256` vs `Q=512` (where only `Q_tile` changed): `elig_blocks`, `sl_res`, and `sel_res` are bit-identical, while evicted shortlist entries shifted `-26,882` (`286,510 → 259,628`) and `avg_bg_nodes` shifted `240.56 → 244.47`;
   - (c) Switching prefill matmuls from W8A32 inline-FWHT to W8A8-PC + WY-64 FP16 NAX + FP16 `tg_probs` introduces `~1e-3` numeric drift that can flip marginal selections/evictions over 32K–64K tokens.

### 7.4 M5 Max Unified-Memory Bandwidth Roofline Analysis

Measured decode memory traffic on Apple M5 Max (`batch_size = 1`, `max_verify_tokens = 1`, no drafting) explains why short/medium-context decode is weight-bandwidth-bound while WSP's advantage grows monotonically with context length:

| Suite (`win0`) | Comparator | `m_init` Weights (`GB`) | `tracked` (`GB`) | Non-Weight KV+State Share | Measured Decode (`tok/s` / `p50 ms`) | Effective Stream (`GB/s`) | WSP G5.2 Ratio vs Comparator (Prefill / Decode) |
|---|---|---:|---:|---:|---:|---:|---|
| **`32K`** | Vanilla Native `i8` | `~28.32` | `30.05` | `~5.8%` | `12.50` / `79.97` | `376` | **`2.43×` prefill / `1.26×` decode** (`64.2s`, `15.76 tok/s`) |
| **`32K`** | Fast Native (`hybrid_exact`) | `28.32` | `30.28` | **`6.5%`** (`6.8%` of weights) | `18.44` / `53.97` | `558` | `0.51×` prefill / `0.85×` decode (`+6.8 ms`) |
| **`64K`** | Vanilla Native `i8` | `~28.33` | `31.14` | `~9.0%` | `9.22` / `108.37` | `287` | **`4.02×` prefill / `1.56×` decode** (`148.7s`, `14.40 tok/s`) |
| **`64K`** | Fast Native (`hybrid_exact`) | `28.33` | `31.44` | `9.9%` (`11.0%` of weights) | `17.42` / `57.23` | `548` | `0.68×` prefill / `0.83×` decode (`+9.5 ms`) |
| **`128K`** | Fast Native (`hybrid_exact`) | `28.33` | `33.77` | **`16.1%`** (`19.2%` of weights) | `15.84` / `62.85` | `535` | **`1.03×` prefill (`0.97×` time) / `0.83×` decode / `1.01×` wall / `-1.99 GB` tracked** |

- **Physical Weight-Streaming Bound at `32K`:** `native_hybrid_exact` at `18.44 tok/s` (`53.97 ms/tok`) already sustains `~558 GB/s` effective traffic (`~522 GB/s` from `28.32 GB` 27B weights alone — ~88%+ of practical M5 Max weight-streaming bandwidth), while the entire `32K` INT8 KV + state delta is only `1.95 GB` (`6.5%` of total traffic / `6.8%` of weights, `~3.5 ms/tok`). Even a zero-overhead sparse attention engine (`0 ms` KV/router) could reach at most `~19.7–20.0 tok/s` (`~1.07×–1.08×`), making a `>= 1.2×` decode speedup over `native_hybrid_exact` (`>= 22.1 tok/s`, `< 45.2 ms`, `> 627 GB/s` for weights alone) physically impossible at `32K` under batch-1, non-speculative 27B HINT8 weights.
- **Residual WSP Decode Overhead (`+6.8 ms` at `32K`, `+9.5 ms` at `64K`, `+10.6 ms` at `128K`):** Decomposes into (1) `~5.0–5.5 ms/tok` from the 4-kernel P6 decode router across 16 layers (plus BG expansion at `64K`/`128K`), (2) `~1.0–1.5 ms/tok` from unstacked GDN/QKV decode GEMVs vs `hybrid_photon.zig`, and (3) `+1.55 GB` extra candidate-model weights (`m_init = 29.88 GB` vs native `28.33 GB`, `~2.8 ms/tok` at `558 GB/s`).
- **Regime Summary:** Against **Vanilla Native `i8`**, WSP G5.2 already achieves **`1.26×` decode / `2.43×` prefill at `32K`** and **`1.56×` decode / `4.02×` prefill at `64K`**. Against **Fast Native (`native_hybrid_exact`)**, WSP G5.2 achieves the **full prefill (`0.97×`), wall-time (`0.99×`), and memory (`-1.99 GB` tracked, `-0.72 GB` driver) crossover at `128K`** while holding PPL within `+2.80%` at a fixed `1024 MiB` KV cap.
