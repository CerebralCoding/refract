# Apple M5 Max Single-Stream & Prefill Performance Pass (`PERF-SPRINT-1`)

**Hardware:** Apple M5 Max (`40` GPU cores, `48 MB` SLC, `614 GB/s` UMA peak bandwidth, `Apple10` NAX, `128 GiB` unified memory)
**Toolchain:** Zig `0.17.1`, Metal 4 (`-std=metal4.0` / `-std=metal4.1`, Mach-O `minos 26.0`), `-Doptimize=ReleaseFast`
**Baseline Commit:** `35d2c03` (`REFRACT-UNIFY-DEFAULT`)
**Authoritative Raw JSON:** [benchmarks/results/m5_max_perf_pass1.json](results/m5_max_perf_pass1.json)

All measurements below are serialized, warm, live Apple M5 Max runs on real distilled `RFRT` v1 checkpoints (`is_synthetic_fixture=false`: `smolphoton-{135m,360m,1.7b}.rfrt`, `smolvlm-photon-500m.rfrt`) using default **`RecGen` + `i8-nax16` + `kv-i8` + physical lower-encoder release (`0` lower-encoder decode dispatches, `live_buffer_count == 0`)**, generating `64` tokens (`max_seq=8,192`) on held-out WikiText-2 prompts.

---

## 1. Executive Summary (`35d2c03` Baseline vs `PERF-SPRINT-1` Final)

| Model | Mode | Prompt | Baseline `35d2c03` (`tok/s`) | Final (`tok/s`) | Speedup | Baseline GPU (`ms`) | Final GPU (`ms`) | Final GPU BW (`GB/s`, `% 614`) | CBs | Dispatches | Live GPU (`MB`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`SmolPHOTON-135M`** | `K=0` | `64` | `1,043.2` | **`1,880.8`** | **`+80.3%` (`1.80×`)** | `42.74` | `30.27` | `142.3` (`23.2%`) | `64 -> 4` | `11,488 -> 6,716` | `213.8` |
| **`SmolPHOTON-135M`** | `K=0` | `2,048` | `950.4` | **`1,793.7`** | **`+88.7%` (`1.89×`)** | `49.27` | `31.95` | `134.8` (`22.0%`) | `64 -> 4` | `11,488 -> 6,716` | `213.8` |
| **`SmolPHOTON-135M`** | `K=0` | `7,936` | `929.9` | **`1,634.7`** | **`+75.8%` (`1.76×`)** | `50.20` | `35.32` | `121.9` (`19.9%`) | `64 -> 4` | `11,488 -> 6,716` | `213.8` |
| **`SmolPHOTON-135M`** | `K=4` | `64` | `1,040.4` | **`1,851.9`** | **`+78.0%` (`1.78×`)** | `43.72` | `30.76` | `140.1` (`22.8%`) | `64 -> 4` | `11,500 -> 6,728` | `218.9` |
| **`SmolPHOTON-135M`** | `K=4` | `2,048` | `775.3` | **`1,624.3`** | **`+109.5%` (`2.10×`)** | `62.28` | `35.34` | `121.9` (`19.9%`) | `64 -> 4` | `12,376 -> 6,728` | `218.9` |
| **`SmolPHOTON-135M`** | `K=4` | `7,936` | `767.4` | **`1,520.6`** | **`+98.1%` (`1.98×`)** | `64.43` | `38.29` | `112.5` (`18.3%`) | `64 -> 4` | `12,376 -> 6,932` | `218.9` |
| **`SmolPHOTON-360M`** | `K=0` | `64` | `752.6` | **`1,145.9`** | **`+52.3%` (`1.52×`)** | `65.79` | `51.68` | `211.6` (`34.5%`) | `64 -> 4` | `13,088 -> 7,616` | `466.1` |
| **`SmolPHOTON-360M`** | `K=0` | `2,048` | `699.4` | **`1,092.3`** | **`+56.2%` (`1.56×`)** | `71.79` | `54.02` | `202.5` (`33.0%`) | `64 -> 4` | `13,088 -> 7,616` | `466.1` |
| **`SmolPHOTON-360M`** | `K=0` | `7,936` | `681.8` | **`1,052.7`** | **`+54.4%` (`1.54×`)** | `74.53` | `56.60` | `193.2` (`31.5%`) | `64 -> 4` | `13,088 -> 7,616` | `466.1` |
| **`SmolPHOTON-360M`** | `K=4` | `64` | `750.6` | **`1,143.2`** | **`+52.3%` (`1.52×`)** | `65.68` | `51.78` | `211.2` (`34.4%`) | `64 -> 4` | `13,100 -> 7,628` | `474.5` |
| **`SmolPHOTON-360M`** | `K=4` | `2,048` | `583.6` | **`1,025.4`** | **`+75.7%` (`1.76×`)** | `90.17` | `58.18` | `188.0` (`30.6%`) | `64 -> 4` | `14,114 -> 7,810` | `474.5` |
| **`SmolPHOTON-360M`** | `K=4` | `7,936` | `570.7` | **`1,002.2`** | **`+75.6%` (`1.76×`)** | `92.77` | `59.64` | `183.4` (`29.9%`) | `64 -> 4` | `14,114 -> 7,628` | `474.5` |
| **`SmolPHOTON-1.7B`** | `K=0` | `64` | `468.1` | **`565.9`** | **`+20.9%` (`1.21×`)** | `117.92` | `108.74` | **`431.7` (`70.3%`)** | `64 -> 4` | `9,888 -> 5,816` | `1,696.5` |
| **`SmolPHOTON-1.7B`** | `K=0` | `2,048` | `452.8` | **`555.6`** | **`+22.7%` (`1.23×`)** | `122.18` | `110.64` | **`424.3` (`69.1%`)** | `64 -> 4` | `9,888 -> 5,816` | `1,696.5` |
| **`SmolPHOTON-1.7B`** | `K=0` | `7,936` | `430.5` | **`544.3`** | **`+26.4%` (`1.26×`)** | `124.36` | `112.89` | **`415.8` (`67.7%`)** | `64 -> 4` | `9,888 -> 5,816` | `1,696.5` |
| **`SmolPHOTON-1.7B`** | `K=4` | `64` | `468.6` | **`566.0`** | **`+20.8%` (`1.21×`)** | `117.54` | `108.81` | **`431.4` (`70.3%`)** | `64 -> 4` | `9,900 -> 5,828` | `1,722.0` |
| **`SmolPHOTON-1.7B`** | `K=4` | `2,048` | `387.1` | **`543.1`** | **`+40.3%` (`1.40×`)** | `144.40` | `112.93` | **`415.7` (`67.7%`)** | `64 -> 4` | `10,638 -> 5,828` | `1,722.0` |
| **`SmolPHOTON-1.7B`** | `K=4` | `7,936` | `382.2` | **`532.9`** | **`+39.4%` (`1.39×`)** | `146.75` | `115.13` | **`407.7` (`66.4%`)** | `64 -> 4` | `10,638 -> 5,828` | `1,722.0` |
| **`SmolVLM-PHOTON-500M`** (`512×512`) | `K=0` | img+txt | `709.1` | **`1,121.8`** | **`+58.2%` (`1.58×`)** | `70.96` | `52.87` | `vis_gpu=22.20 ms` | `64 -> 4` | `0` vis / `0` low | `686.1 -> 464.7` |
| **`SmolVLM-PHOTON-500M`** (`512×512`) | `K=4` | img+txt | `587.0` | **`1,022.0`** | **`+74.1%` (`1.74×`)** | `89.31` | `58.32` | `vis_gpu=23.09 ms` | `64 -> 4` | `0` vis / `0` low | `694.3 -> 472.9` |

**Prefill Throughput (`K=0` `7,936`-tok WikiText-2):**
- `SmolPHOTON-135M`: `64,473 -> 66,835 tok/s` (`+3.7%`, `123.1 -> 118.7 ms`)
- `SmolPHOTON-360M`: `29,549 -> 30,664 tok/s` (`+3.8%`, `268.6 -> 258.8 ms`)
- `SmolPHOTON-1.7B`: `17,247 -> 17,733 tok/s` (`+2.8%`, `460.1 -> 447.5 ms`; `ctx=64`: `+10.5%`, `41.2 -> 37.3 ms`)

---

## 2. Step-by-Step Profiling Breakdown

### Step 0 Diagnosis (`35d2c03` Baseline)

Profiling `35d2c03` on M5 Max (`zig build bench -Doptimize=ReleaseFast -- --perf-pass`) exposed four distinct bottlenecks across the `64`-token decode loop:
1. **Per-token host-sync & CPU logit scan (`~18.6–24.3 ms` non-GPU overhead per 64 tokens):** Submitting `64` synchronous single-token CommandBuffers paid `11.5–17.1 ms` in Metal wait/schedule gaps, `3.9–5.3 ms` in host encoding (including per-dispatch `@autoreleasepool` in `bridge.m`), and `2.0–3.4 ms` scanning `49,152` FP32 logits (`196 KiB`) on CPU every token.
2. **Dispatch/barrier saturation & unfused elementwise kernels (`9,888–13,088` dispatches / 64 tokens):** Small-dim models (`135M`, `360M`) spent most GPU time in dispatch launch latency and redundant DRAM round-trips across separate `residual_add`, `rmsnorm`, `Q/K/V` projections, `RoPE + KV append`, `Gate/Up/SiLU`, `f32->f16` casts, and single-SG SWA SDPA.
3. **Redundant `K=4` recall block re-materialization (`+17.4–28.3 ms` at `2K–8K`):** On every `16`-token coarse boundary, `K=4` ran `dec[0]` (`H=16` halo + `16` target tokens = `128` rows) on all `4` selected blocks even when the Lightning Indexer selected the exact same blocks as the previous boundary.
4. **Weight traffic ceiling at `1.7B` (`699.5 MB/tok` amortized INT8 weights):** `1.7B` already runs near DRAM bandwidth (`70.3%` of `614 GB/s` GPU peak at `ctx=64`), motivating an honest evaluation of group-32 INT4 (`Target 4`).

### Progression Across Targets (`gen=64`, `i8-nax16` + `kv-i8` + lower release)

| Scale & Prompt | `35d2c03` Baseline | + Target 1 (GPU Argmax + Fused CB) | + Target 2 (Kernel Fusions + 8-SG SDPA) | + Target 3 (Recall Dedup Cache) | Total Gain |
|---|---:|---:|---:|---:|---:|
| **`135M` `K=0` `ctx=64`** | `1,043.2` (`42.74 ms` GPU, `18.61 ms` host) | `1,312.8` (`+25.8%`, `5.46 ms` host) | `1,856.9` (`30.69 ms` GPU, `6,716` disp) | **`1,880.8`** (`30.27 ms` GPU, `3.75 ms` host) | **`+80.3%`** |
| **`135M` `K=4` `ctx=2048`** | `775.3` (`62.28 ms` GPU) | `952.8` (`+22.9%`) | `1,481.5` (`38.91 ms` GPU, `7,340` disp) | **`1,624.3`** (`35.34 ms` GPU, `0/12` mat) | **`+109.5%`** |
| **`135M` `K=4` `ctx=7936`** | `767.4` (`64.43 ms` GPU) | `920.2` (`+19.9%`) | `1,428.0` (`40.83 ms` GPU, `7,340` disp) | **`1,520.6`** (`38.29 ms` GPU, `4/12` mat) | **`+98.1%`** |
| **`360M` `K=0` `ctx=64`** | `752.6` (`65.79 ms` GPU, `19.25 ms` host) | `891.4` (`+18.4%`, `5.65 ms` host) | `1,149.0` (`51.52 ms` GPU, `7,616` disp) | **`1,145.9`** (`51.68 ms` GPU, `4.17 ms` host) | **`+52.3%`** |
| **`360M` `K=4` `ctx=2048`** | `583.6` (`90.17 ms` GPU) | `662.1` (`+13.5%`) | `949.6` (`62.89 ms` GPU, `8,336` disp) | **`1,025.4`** (`58.18 ms` GPU, `1/12` mat) | **`+75.7%`** |
| **`360M` `K=4` `ctx=7936`** | `570.7` (`92.77 ms` GPU) | `645.0` (`+13.0%`) | `914.4` (`65.50 ms` GPU, `8,336` disp) | **`1,002.2`** (`59.64 ms` GPU, `0/12` mat) | **`+75.6%`** |
| **`1.7B` `K=0` `ctx=64`** | `468.1` (`117.92 ms` GPU, `18.80 ms` host) | `519.0` (`+10.9%`, `5.54 ms` host) | `565.8` (`108.69 ms` GPU, `5,816` disp) | **`565.9`** (`108.74 ms` GPU, `4.36 ms` host) | **`+20.9%`** |
| **`1.7B` `K=4` `ctx=2048`** | `387.1` (`144.40 ms` GPU) | `424.2` (`+9.6%`) | `491.9` (`124.93 ms` GPU, `6,344` disp) | **`543.1`** (`112.93 ms` GPU, `0/12` mat) | **`+40.3%`** |
| **`1.7B` `K=4` `ctx=7936`** | `382.2` (`146.75 ms` GPU) | `417.6` (`+9.3%`) | `482.6` (`127.34 ms` GPU, `6,344` disp) | **`532.9`** (`115.13 ms` GPU, `0/12` mat) | **`+39.4%`** |

### What Each Shipped Target Delivered

- **Target 1 — 2-Stage GPU `argmax_f32` + Multi-Step Fused CommandBuffer Greedy Decode (`src/metal/photon_runtime.zig`, `kernels/photon_ops.metal`):**
  - Replaced the `196 KiB` CPU logit scan (`2.0–3.4 ms` / 64 tok -> **`0.008–0.022 ms`**) with a deterministic lowest-index-wins 2-stage GPU reduction (`argmax_stage1_f32` + `argmax_stage2_f32`, non-finite NaN/Inf guarded) writing `1 × u32` directly into `step_tok_buf`.
  - Encoded up to `16` consecutive greedy `RecGen` decode steps (bounded to `8` when EOS checking is active, snapping to `16`-token coarse boundaries when `K>0`) into **ONE CommandBuffer** (`64 -> 4` CBs), cutting sync wait from `11.5–17.1 ms` down to **`0.86–2.40 ms`**.
  - Added exact mid-batch EOS rollback (`FusedStepSnapshot` + `fused_token_recs`) so stopping on EOS restores 100% bit-identical `active_token_rec`, `logits_readback`, and `GenerationCounters` (verified `0.0` ULP in `tests/perf_opt_test.zig`).
- **Target 2 — M5 Max Kernel Fusions, 8-SG SWA SDPA & Zero-Autoreleasepool Dispatch (`kernels/photon_int8.metal`, `kernels/photon_ops.metal`, `src/metal/bridge.m`):**
  - Cut total decode dispatches by **`41.2%–41.8%`** (`11,488 -> 6,716` at `135M`, `13,088 -> 7,616` at `360M`, `9,888 -> 5,816` at `1.7B`) and host encoding time by **`~38%`** (`4.49 -> 2.55 ms` at `1.7B`) via:
    - `matvec_i8_qkv_f32` (1 dispatch reading `normed` once for Q, K, V)
    - `matvec_i8_swiglu_f32` (1 dispatch fusing `W_gate`, `W_up`, and `SiLU(gate)*up`)
    - `matvec_i8_add_residual_f32` (fuses `W_o + x` and `W_down + x` epilogue)
    - `residual_add_rmsnorm_f32`, `rmsnorm_f32_to_f16`, `residual_add_rmsnorm_f32_to_f16`, `silu_mul_f32_to_f16` (fusing residual add, RMSNorm, SwiGLU, and `f32->f16` prefill casts)
    - `rope_qk_swa_ring_append_f32`, `rope_qk_kv_append_f32`, `rope_qk_kv_append_i8_f32` (1 dispatch for RoPE Q/K + KV/ring cache write)
    - 8-SG (`256`-thread) `causal_sdpa_swa[_recall]_f32` with `head_dim == 64` register-resident fast path and branchless ring wrap
    - Removal of per-dispatch `@autoreleasepool` in `src/metal/bridge.m`.
- **Target 3 — Incremental Recall-Slot Dedup Cache (`K=4`, `src/metal/photon_runtime.zig`, `kernels/photon_ops.metal`):**
  - Tracks resident meta-block IDs in `recall_kv` slots `0..K-1`. On each `16`-token coarse boundary, reuses already-materialized slots (using cycle-safe slot permutation via scratch `decode_layout.tf.{k,v}` when slot order shifts, or a zero-dispatch fast path on 100% match) and runs `dec[0]` (`H=16` halo + `16` target) **only on newly selected block IDs**, writing directly to target slots with `kv_cache_append_strided_tail_indexed_f32`.
  - On real WikiText-2 `2K`–`8K` prompts (`12` block slots requested across 3 decode meta-boundaries), the cache achieved **`66.7%–100%` block reuse** (`0/12` materialized on `1.7B` `2K`/`8K`, `360M` `8K`, `135M` `2K`; `1/12` on `360M` `2K`; `4/12` on `135M` `8K`), bringing **`SmolPHOTON-1.7B K=4` to `97.7%–97.9%` of `K=0` speed** (`543.1` vs `555.6 tok/s` at `2K`, `532.9` vs `544.3 tok/s` at `8K`) with **0.0 ULP bit-identical** logits and tokens!

---

## 3. Isolated Kernel Bandwidth vs Apple M5 Max `614 GB/s` Peak

Measured in back-to-back single-CB bursts (`zig build bench -Doptimize=ReleaseFast -- --perf-pass`, `M5 Max 614 GB/s` DRAM peak; `>100%` reflects `48 MB` SLC cache residency on repeated bursts):

| Kernel | Shape (`1.7B` / `360M` / `135M`) | Bytes/Disp | Mean GPU (`us`) | Achieved BW (`GB/s`) | `% M5 Max 614 GB/s` |
|---|---|---:|---:|---:|---:|
| `matvec_i8_per_row_f32` | `[1,576]×[1536,576]` (`135M FFN`) | `0.86 MiB` | `16.13` | `55.8` | `9.1%` (launch-bound) |
| `matvec_i8_per_row_f32` | `[1,960]×[2560,960]` (`360M FFN`) | `2.37 MiB` | `20.14` | `123.2` | `20.1%` |
| `matvec_i8_per_row_f32` | `[1,2048]×[2048,2048]` (`1.7B Attn`) | `4.02 MiB` | `25.13` | `167.9` | `27.3%` |
| `matvec_i8_per_row_f32` | `[1,2048]×[8192,2048]` (`1.7B FFN`) | `16.07 MiB` | `38.39` | `439.0` | `71.5%` |
| `matvec_i8_per_row_f32` | `[1,8192]×[2048,8192]` (`1.7B Down`) | `16.05 MiB` | `26.21` | `641.9` | `104.5%` (SLC) |
| `matvec_i8_per_row_f32` | `[1,2048]×[49152,2048]` (`1.7B LMHead`) | `96.38 MiB` | **`162.61`** | **`621.5`** | **`101.2%`** (vs `167.37 us` / `603.9 GB/s` baseline) |
| **`matvec_i8_qkv_f32`** (fused) | `[1,2048]->3×2048` (`1.7B QKV`) | `12.05 MiB` | **`16.03`** | **`788.4`** | **`128.4%`** (vs `3 × 25.1 us` unfused) |
| **`matvec_i8_swiglu_f32`** (fused) | `[1,2048]->8192` (`1.7B Gate+Up`) | `32.10 MiB` | **`36.31`** | **`927.1`** | **`151.0%`** (vs `2 × 38.4 + 1.0 us` unfused) |
| **`matvec_i8_add_residual`** (fused) | `[1,8192]->2048` (`1.7B Down+Res`) | `16.05 MiB` | **`21.24`** | **`792.6`** | **`129.1%`** (vs `26.2 + 0.9 us` unfused) |
| `rmsnorm_f32` / `residual_add_f32` / `silu_mul_f32` | `[1,2048]` / `[2048]` / `[8192]` | `24–96 KiB` | `2.93 / 0.92 / 1.03` | `8.4 / 26.7 / 95.1` | Eliminated on hot decode paths via fusion |

### Microarchitecture Findings & Dropped Kernel Experiments (Zero Dead Code)

1. **`uint4` 16-byte loads + `simd_groups=2` in `matvec_i8` (DROPPED):** Loading `uint4` (`16B/lane`) with `float4×4` registers dropped occupancy on Apple10 M5 Max and regressed `[1,2048]×[8192,2048]` from `37.18 us -> 60.77 us`. Keeping `2×` unrolled `packed_char4` (`32 × 4B = 128B` exact cacheline per SIMD-group) with `simd_groups = 4` maximized occupancy and sustained `621.5 GB/s` on the `96.4 MiB` `LMHead` (exceeding `48 MB` SLC).
2. **Fused `small_m` (`2 <= M <= 4`) `QKV`/`SwiGLU`/`AddResidual` kernels (DROPPED):** Testing fused multi-row kernels on `dec[2]` (`M=2` prefix steps) regressed `SmolPHOTON-1.7B` from `566.7 -> 555.9 tok/s` (`+2.36 ms` GPU) because the unrolled-less 1-row/SG loop thrashed L1 on `8192×2048` FFN projections. Reverted cleanly.

---

## 4. Fair Comparison Against Updated Split-K Vanilla `SmolLM2`

Per the fairness rule, **all shared low-level fused kernels** (`matvec_i8_qkv`, `matvec_i8_swiglu`, `matvec_i8_add_residual`, `residual_add_rmsnorm[_to_f16]`, `rmsnorm_f32_to_f16`, `silu_mul_f32_to_f16`, `rope_qk_kv_append[_i8]`) were wired into `benchmarks/vanilla_metal.zig` (Vanilla FP32 CPU-vs-Metal parity verified PASS: `135M 5.22e-5`, `360M 2.77e-5`, `1.7B 4.96e-5`, `16/16` tokens, `0` leaks).

The table below compares **both engines under the identical single-step `stepToken` ITL loop** (`--vs-vanilla`, `i8-nax16` + `kv-i8`, Split-K FlashDecoding active on Vanilla for `kv_len >= 512`) alongside `SmolPHOTON`'s multi-step fused CB greedy peak (`generate()`):

| Scale | Prompt | Vanilla `SmolLM2` (Updated Shared Fused + Split-K, `tok/s`) | `SmolPHOTON` `K=0` Single-Step ITL (`tok/s`, vs Vanilla) | `SmolPHOTON` `K=4` Single-Step ITL (`tok/s`, vs Vanilla) | `SmolPHOTON` `K=0` / `K=4` Fused CB Peak (`tok/s`) | Live GPU `driver` (Vanilla vs PHOTON `K=4`) |
|---|---:|---:|---:|---:|---:|---|
| **`135M`** | `64` | `477.3` | `1,470.5` (**`3.08×`**) | `1,433.7` (**`3.00×`**) | **`1,880.8`** / **`1,851.9`** | `333.9` vs `218.9 MB` |
| **`135M`** | `2,048` | `330.6` | `1,388.4` (**`4.20×`**) | `1,320.9` (**`4.00×`**) | **`1,793.7`** / **`1,624.3`** | `333.9` vs `218.9 MB` |
| **`135M`** | `7,936` | `286.0` | `1,308.9` (**`4.58×`**) | `1,207.8` (**`4.22×`**) | **`1,634.7`** / **`1,520.6`** | `333.9` vs `218.9 MB` |
| **`360M`** | `64` | `368.3` | `926.3` (**`2.51×`**) | `931.2` (**`2.53×`**) | **`1,145.9`** / **`1,143.2`** | `697.7` vs `474.5 MB` |
| **`360M`** | `2,048` | `263.9` | `899.7` (**`3.41×`**) | `852.9` (**`3.23×`**) | **`1,092.3`** / **`1,025.4`** | `697.7` vs `474.5 MB` |
| **`360M`** | `7,936` | `167.8` | `865.2` (**`5.16×`**) | `827.9` (**`4.93×`**) | **`1,052.7`** / **`1,002.2`** | `697.7` vs `474.5 MB` |
| **`1.7B`** | `64` | `211.5` | `508.7` (**`2.41×`**) | `509.1` (**`2.41×`**) | **`565.9`** / **`566.0`** | `2,836.5` vs `1,722.0 MB` |
| **`1.7B`** | `2,048` | `172.8` | `498.7` (**`2.89×`**) | `485.9` (**`2.81×`**) | **`555.6`** / **`543.1`** | `2,836.5` vs `1,722.0 MB` |
| **`1.7B`** | `7,936` | `104.9` | `480.8` (**`4.58×`**) | `482.8` (**`4.60×`**) | **`544.3`** / **`532.9`** | `2,836.5` vs `1,722.0 MB` |

---

## 5. Honest Target 4 Evaluation: Group-32 INT4 (`q4_g32`) — Evaluated & Cleanly Dropped

We implemented and benchmarked **two** pure-Zig + custom Metal 4 group-32 INT4 formats (keeping `i8-nax16` as the lossless default) against the strict joint gate (**`>= 1.35×` speedup at `1.7B` AND clean held-out WikiText-2 `val_ppl_512` + `2K` verbatim needle recall**):

1. **Symmetric `q4_g32`** (`[-7, 7]` packed nibbles + `f16` scale = `0.5625 B/weight`, isolated `1.7B LMHead` `76.13 us` / `746.4 GB/s`, `1.7B` live GPU `1,134.3 MB` vs `1,696.5 MB`):
2. **Affine `q4_g32`** (`[0, 15]` packed nibbles + `half2 {scale, min}` = `0.625 B/weight`, isolated `1.7B LMHead` `93.17 us` / `677.4 GB/s`, `1.7B` live GPU `1,214.3 MB`):

| Model | Quant Format | `ctx=64` `K=0` (`tok/s`, vs `i8-nax16`) | `ctx=7936` `K=4` (`tok/s`) | `ctx=7936` Prefill (`tok/s`) | Held-Out `val_ppl_512` (`4,088` WikiText-2 targets, `Δ vs i8`) | `360M` `2K` Needle (`K7M4Q9.`) | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| **`135M`** | `f32` / **`i8-nax16`** (kept) | `1,880.8` (`1.00×`) | `1,520.6` | `66,835` | `37.11` / **`37.50`** (`+1.0%` vs `f32`) | — | **KEEP (Default)** |
| **`135M`** | Symmetric `q4_g32` | `1,990.2` (`1.06×`) | `1,610.1` | `52,022` (`-22%`) | `67.85` (**`+80.9%`**) | — | **FAIL (PPL)** |
| **`135M`** | Affine `q4_g32` | — | — | — | `50.10` (**`+33.6%`**) | — | **FAIL (PPL)** |
| **`360M`** | `f32` / **`i8-nax16`** (kept) | `1,145.9` (`1.00×`) | `1,002.2` | `30,664` | `36.22` / **`36.17`** (`-0.1%` vs `f32`) | **`K7M4Q9.` exact** | **KEEP (Default)** |
| **`360M`** | Symmetric `q4_g32` | `1,388.8` (`1.21×`) | `1,191.0` | `22,349` (`-27%`) | `57.72` (**`+59.6%`**) | `K7M4Q9.` exact | **FAIL (PPL)** |
| **`360M`** | Affine `q4_g32` | — | — | — | `51.33` (**`+41.9%`**) | `K7M4Q9.` exact | **FAIL (PPL)** |
| **`1.7B`** | `f32` / **`i8-nax16`** (kept) | `565.9` (`1.00×`) | `532.9` | `17,733` | `38.19` / **`38.49`** (`+0.8%` vs `f32`) | — | **KEEP (Default)** |
| **`1.7B`** | Symmetric `q4_g32` | `788.3` (`1.39×`) | `722.6` | `9,142` (`-48%`) | `51.78` (**`+34.5%`**) | — | **FAIL (PPL + Prefill)** |
| **`1.7B`** | Affine `q4_g32` | `748.4` (`1.32×`) | `691.0` | `9,301` (`-48%`) | `45.69` (**`+18.7%`**) | — | **FAIL (Speed `<1.35×` & PPL)** |

**Honest Decision:** Both naive round-to-nearest `q4_g32` schemes failed the quality gate (`+18.7%` to `+80.9%` `val_ppl_512` degradation across all three scales, plus `1.9×` slower `8K` prefill from F16 dequantization overhead vs native `i8-nax16`). Following the keep-only-clear-wins rule, **all `i4` code, kernels, and CLI flags were cleanly removed** (zero dead code). Lossless **`i8-nax16`** remains the sole quantized weight path (`-0.1%` to `+1.0%` vs FP32 `val_ppl_512`). Proper 4-bit deployment for Refract will require activation-aware / GPTQ-AWQ calibration or QAT during BF16-NAX distillation rather than naive RTN.

---

# Apple M5 Max Concurrent Multi-Session Batched NAX Pass (`PERF-SPRINT-2`)

**Baseline Commit:** `3039d06` (`PERF-SPRINT-1`)
**Authoritative Raw JSON:** [benchmarks/results/m5_max_perf_pass2.json](results/m5_max_perf_pass2.json)
**Command:** `zig build bench -Doptimize=ReleaseFast -- --perf-batch --tag perf_pass2 --json benchmarks/results/m5_max_perf_pass2.json`

All measurements below are serialized, warm, live Apple M5 Max runs (`RecGen` + `i8-nax16` + `kv-i8` + physical lower-encoder release, `0` lower-encoder decode dispatches, `live_buffer_count == 0`, `gen = 64`, `max_seq = 8,192`) using `ExecutionMode.batched_nax` (`MetalBatchedRecGenExecutor`). Aggregate throughput and per-request throughput / ITL latency are reported strictly separately (Mandate §§2, 13).

## 6. Architecture & Isolated M5 Max NAX `M = 1..32` Kernel Tuning

To eliminate `c×` redundant weight streaming across `c` concurrent `RecGen` sessions, `ExecutionMode.batched_nax` stacks `[c, D]` activations across all active sessions inside **ONE shared Metal `CommandBuffer`**:
- **Batched `dec[1]` + `lm_head` (`M = c`):** Reads every `dec[1]` and `lm_head` weight matrix **ONCE** across all `c` sessions (`c == 1`: fused `matvec_i8_*`; `2 <= c <= 3`: `matvec_i8_per_row_small_m_f32`; `c >= 4`: Apple M5 Max NAX `mpp::tensor_ops::matmul2d` `W8A16`), with per-session concurrent `RoPE + SWA ring` and `SWA + Recall SDPA` against strictly private per-session caches and batched 2-stage GPU `argmax_f32`.
- **Batched Synchronized & Staggered Chunk Rollovers:** Batches `dec[2]` (`M = k_adv`), `chunker[2] + enc[2]` (`M = k_meta`), `conv[1..2]` (`M = k_casc`), and `dec[1..2]` prefix prefill (`M = k_casc * R_l`) across whatever subset `k <= c` hits `C_1 = 4` or `C_1 * C_2 = 16` on a given tick.
- **M5 Max Small-M NAX Tile Specialization (`16×64` for `M <= 16`, `32×64` for `17 <= M <= 32`, `64×64` for `M >= 33`):** Eliminates `64`-row NAX tile padding waste at decode batch sizes, cutting `M = 4..32` GPU latency by **`1.48×–1.71×`** over `64×64` tiles:

| Shape | `M` | Kernel | Mean GPU (`us`) | Weight BW (`GB/s`) | Compute (`TFLOP/s`) | vs `64×64` NAX |
|---|---:|---|---:|---:|---:|---:|
| `1.7B FFN (8192×2048)` | `1` | `matvec1` | `20.34` | `826.3` (SLC) | `1.65` | — |
| `1.7B FFN (8192×2048)` | `2` | `small_m` | `22.38` | `751.1` (SLC) | `3.00` | — |
| `1.7B FFN (8192×2048)` | `4` | `nax_16x64` (`small_m: 35.91`) | **`26.00`** | **`646.6`** | **`5.16`** | **`1.71×`** (`44.40 us`) |
| `1.7B FFN (8192×2048)` | `8` | `nax_16x64` | **`26.69`** | **`629.9`** | **`10.06`** | **`1.66×`** (`44.42 us`) |
| `1.7B FFN (8192×2048)` | `16` | `nax_16x64` | **`27.79`** | **`604.9`** | **`19.32`** | **`1.61×`** (`44.75 us`) |
| `1.7B FFN (8192×2048)` | `32` | `nax_32x64` | **`30.37`** | **`553.4`** | **`35.35`** | **`1.48×`** (`44.95 us`) |
| `1.7B LMHead (49152×2048)` | `1` | `matvec1` | `167.87` | `600.8` | `1.20` | — |
| `1.7B LMHead (49152×2048)` | `8` | `nax_16x64` | **`191.29`** | **`527.3`** | **`8.42`** | **`1.24×`** (`237.42 us`) |
| `1.7B LMHead (49152×2048)` | `16` | `nax_16x64` | **`197.17`** | **`511.5`** | **`16.34`** | **`1.22×`** (`240.84 us`) |
| `1.7B LMHead (49152×2048)` | `32` | `nax_32x64` | **`219.80`** | **`458.9`** | **`29.31`** | **`1.15×`** (`252.77 us`) |

## 7. `SmolPHOTON-1.7B` vs Fair Batched NAX + Split-K Vanilla `SmolLM2-1.7B` (`ctx = 7,936`, `kv-i8`, `gen = 64`)

Per the fairness rule, a matching `VanillaMetalBatch` runner (`benchmarks/vanilla_metal.zig`) shares the exact same `M = c` NAX `W8A16` (`16×64`/`32×64`/`64×64`), `small_m`, fused `residual_add_rmsnorm[_to_f16]`, fused `silu_mul_f32_to_f16`, fused `rope_qk_kv_append_i8`, Split-K FlashDecoding, and batched GPU `argmax_f32` kernels.
- **Fair Batched Vanilla FP32 Parity Gates (`c = 4` mixed prompt lengths, `16` decode steps, `0` leaks):** `SmolLM2-135M` **`0.000e0`** (`64/64` exact), `SmolLM2-1.7B` **`0.000e0`** (`64/64` exact).

| Concurrency | Fair Batched NAX + Split-K Vanilla `SmolLM2-1.7B` (Agg / Per-Req, ITL p50/p95, KV, Driver) | **`SmolPHOTON-1.7B` `K=4` (`batched_nax`, `f=1`, Agg / Per-Req, ITL p50/p95, KV, Driver)** | **`SmolPHOTON-1.7B` `K=0` (`batched_nax`, `f=1`, Agg / Per-Req, ITL p50/p95, KV, Driver)** | `f=4` Fused CB Peak (`K=4` / `K=0` vs Vanilla `f=4`) | Speedup (`K=4` vs Fair Vanilla) |
|---:|---|---|---|---|---:|
| **`c = 1`** | `104.6` / `104.6 tok/s`, `9.55`/`9.58 ms`, `816 MB`, `2.77 GiB` | **`481.7`** / `481.7 tok/s`, `1.44`/`5.22 ms`, `31.5 MB`, `1.68 GiB` | **`491.9`** / `491.9 tok/s`, `1.41`/`3.43 ms`, `25.5 MB`, `2.66 GiB` | — | **`4.61×`** |
| **`c = 2`** | `134.5` / `67.2 tok/s`, `14.81`/`14.84 ms`, `1,632 MB`, `3.57 GiB` | **`830.2`** / `415.1 tok/s`, `1.58`/`5.95 ms`, `63.0 MB`, `1.73 GiB` | **`904.6`** / `452.3 tok/s`, `1.53`/`5.86 ms`, `51.0 MB`, `2.69 GiB` | — | **`6.17×`** |
| **`c = 4`** | `150.1` / `37.5 tok/s`, `26.45`/`26.54 ms`, `3,264 MB`, `5.16 GiB` | **`1,434.8`** / `358.7 tok/s`, `1.96`/`6.88 ms`, `126.0 MB`, `1.84 GiB` | **`1,472.1`** / `368.0 tok/s`, `1.93`/`6.74 ms`, `102.0 MB`, `2.75 GiB` | — | **`9.56×`** |
| **`c = 8`** | `168.1` / `21.0 tok/s`, `47.13`/`47.44 ms`, `6,528 MB`, `8.36 GiB` | **`2,647.3`** / `330.9 tok/s`, `2.15`/`7.36 ms`, `252.0 MB`, `2.05 GiB` | **`2,773.4`** / `346.7 tok/s`, `2.04`/`7.10 ms`, `204.0 MB`, `2.85 GiB` | **`2,798.5`** / **`2,921.9`** vs `169.1` | **`15.75×`** (`16.55×` `f=4`) |
| **`c = 16`** | `178.6` / `11.2 tok/s`, `88.64`/`88.93 ms`, **`13,056 MB`**, **`14.74 GiB`** | **`4,385.6`** / `274.1 tok/s`, `2.53`/`9.39 ms`, **`504.0 MB`**, **`2.46 GiB`** | **`4,722.4`** / `295.1 tok/s`, `2.34`/`8.92 ms`, `408.0 MB`, `3.07 GiB` | **`4,602.7`** / **`4,958.7`** vs `178.7` | **`24.56×`** (`25.76×` `f=4`) |
| **`c = 32`** | *(KV-BW saturated ~179 tok/s, ~26.1 GB KV)* | **`6,260.1`** / `195.6 tok/s`, `3.49`/`13.32 ms`, **`1,008.0 MB`**, **`3.30 GiB`** | **`7,035.9`** / `219.9 tok/s`, `3.10`/`12.33 ms`, `816.0 MB`, `3.51 GiB` | **`6,419.2`** / **`7,282.4`** | — (`3.30 GiB` total) |

- **Before-vs-After Scheduler Anchor (`1.7B`, `K=4`, `ctx=7,936`, `c = 8`):**
  - Old `batched_command_buffer` (`M = 1` per session): `531.3 tok/s` (`66.4`/req, `925.08 ms` GPU)
  - New `batched_nax` (`M = 8` weight-sharing, **staggered** mod-4 prompt lengths): **`1,612.8 tok/s`** (`201.6`/req, **`3.04×`** faster!)
  - New `batched_nax` (`M = 8` weight-sharing, synchronized): **`2,647.3 tok/s`** (`330.9`/req, **`4.98×`** faster; **`2,798.5 tok/s`** with `f=4`!)
- **Physical Explanation of the `24.6×` Gap at `c = 16`:** Weight-sharing removes the `~1.7 GB` weight bottleneck on BOTH engines, exposing the **unshared per-session KV cache** on Vanilla (`16 × 816 MB = 13.06 GB` streamed on every token, collapsing Vanilla to `178.6 tok/s` aggregate / `11.2 tok/s` per request and `14.74 GiB` live GPU). PHOTON's `O(1)` SWA + `K=4` sparse recall keeps total KV at **`504 MB`** (`25.9×` smaller) and live GPU at **`2.46 GiB`** (`6.0×` smaller), letting Apple M5 Max NAX sustain **`4,385.6 tok/s`** (`274.1 tok/s`/user, `2.53 ms` p50 ITL)!

## 8. Full `SmolPHOTON-{135M, 360M, 1.7B}` Concurrency Scaling (`c = 1..32`, `ctx = 2,048` & `7,936`, `i8-nax16` + `kv-i8`)

| Model | Mode | Context | `c = 1` (`f=1`) | `c = 2` (`f=1`) | `c = 4` (`f=1`) | `c = 8` (`f=1`) | `c = 16` (`f=1`) | `c = 32` (`f=1`) | `c = 32` (`f=4` CB) | `c = 32` Per-Req (`f=1`), ITL p50/p95 | `c = 32` KV / Live GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`135M`** | `K=0` | `2,048` | `1,390.8` | `2,390.0` | `3,879.7` | `7,352.8` | `13,047.4` | **`19,645.9`** | — | `613.9 tok/s`, `1.19`/`3.86 ms` | `90.5 MB` / `0.43 GiB` |
| **`135M`** | `K=0` | `7,936` | `1,327.9` | `2,294.2` | `3,708.5` | `7,057.5` | `12,626.0` | **`19,156.1`** | **`21,309.1`** | `598.6 tok/s`, `1.18`/`4.45 ms` | `90.5 MB` / `0.49 GiB` |
| **`135M`** | `K=4` | `2,048` | `1,308.6` | `2,152.1` | `3,678.6` | `6,606.9` | `10,957.2` | **`15,093.6`** | — | `471.7 tok/s`, `1.28`/`4.76 ms` | `111.5 MB` / `0.59 GiB` |
| **`135M`** | `K=4` | `7,936` | `1,223.5` | `1,989.9` | `3,451.5` | `6,168.6` | `10,276.5` | **`14,195.9`** | **`15,292.4`** | `443.6 tok/s`, `1.25`/`5.10 ms` | `111.5 MB` / `0.48–0.60 GiB` |
| **`360M`** | `K=0` | `2,048` | `893.0` | `1,561.9` | `2,681.6` | `5,140.0` | `9,039.7` | **`13,198.9`** | — | `412.5 tok/s`, `1.71`/`6.04 ms` | `171.0 MB` / `0.89 GiB` |
| **`360M`** | `K=0` | `7,936` | `871.3` | `1,517.0` | `2,587.4` | `5,013.2` | `8,832.5` | **`12,738.0`** | **`13,606.1`** | `398.1 tok/s`, `1.70`/`7.34 ms` | `171.0 MB` / `0.98 GiB` |
| **`360M`** | `K=4` | `2,048` | `854.1` | `1,448.5` | `2,456.9` | `4,492.7` | `7,430.0` | **`10,293.2`** | — | `321.7 tok/s`, `1.81`/`6.66 ms` | `211.0 MB` / `1.12 GiB` |
| **`360M`** | `K=4` | `7,936` | `838.1` | `1,440.2` | `2,408.7` | `4,449.2` | `7,111.4` | **`9,599.1`** | **`10,127.5`** | `300.0 tok/s`, `1.81`/`8.05 ms` | `211.0 MB` / `1.13 GiB` |
| **`1.7B`** | `K=0` | `2,048` | `497.7` | `921.4` | `1,508.3` | `2,789.8` | `4,839.8` | **`7,280.3`** | — | `227.5 tok/s`, `3.09`/`10.41 ms` | `816.0 MB` / `3.25 GiB` |
| **`1.7B`** | `K=0` | `7,936` | `491.9` | `904.6` | `1,472.1` | `2,773.4` | `4,722.4` | **`7,035.9`** | **`7,282.4`** | `219.9 tok/s`, `3.10`/`12.33 ms` | `816.0 MB` / `3.51 GiB` |
| **`1.7B`** | `K=4` | `2,048` | `486.4` | `898.8` | `1,466.2` | `2,700.6` | `4,481.9` | **`6,467.1`** | — | `202.1 tok/s`, `3.49`/`11.33 ms` | `1,008.0 MB` / `3.30 GiB` |
| **`1.7B`** | `K=4` | `7,936` | `481.7` | `830.2` | `1,434.8` | `2,647.3` | `4,385.6` | **`6,260.1`** | **`6,419.2`** | `195.6 tok/s`, `3.49`/`13.32 ms` | `1,008.0 MB` / `3.30 GiB` |

*(Step D finding: `fused_greedy_steps = 4` (`C_1 = 4` steps/CB, `64 -> 16` CBs) adds `+11.2%` at `135M K=0 c=32` (`19,156 -> 21,309 tok/s`), `+6.8%` at `360M K=0 c=32` (`12,738 -> 13,606 tok/s`), and `+2.5%–5.0%` at `1.7B` (`4,386 -> 4,603` at `c=16`, `6,260 -> 6,419` at `c=32`), while remaining opt-in via `SchedulerConfig.fused_greedy_steps` so default `stepTick()` preserves exact single-token ITL & mid-flight cancellation.)*
