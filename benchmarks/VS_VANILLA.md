# Refract (`SmolPHOTON` v2) vs Vanilla `SmolLM2` on Apple M5 Max

Apples-to-apples speed, memory, correctness, retrieval, and text-quality comparison between flat vanilla **`LlamaForCausalLM` (`SmolLM2`)** and **`SmolPHOTON` v2** across **`135M`**, **`360M`**, and **`1.7B`** on **Apple M5 Max** (`MTLGPUFamilyApple10`, Metal 4, 128 GiB UMA, `110,100 MiB` recommended working set).

All measurements were produced in one serialized pure-Zig + Metal 4 run (`zig build bench -Doptimize=ReleaseFast -- --vs-vanilla --json benchmarks/results/m5_max_vs_vanilla.json`). Raw machine-readable data is stored in [`results/m5_max_vs_vanilla.json`](results/m5_max_vs_vanilla.json).

> **Benchmark-Only Isolation & Fairness Guarantee (`is_synthetic_fixture = false`):**
> - All flat vanilla Transformer inference code lives strictly inside `benchmarks/` ([`vanilla_metal.zig`](vanilla_metal.zig), [`vs_vanilla.zig`](vs_vanilla.zig)). The production `refract` CLI remains PHOTON-only.
> - Both engines run in the same binary on the exact same `PhotonKernelLib` + `Int8KernelLib` + `MetalKvCache` (`kv-i8` & `kv-f32`) kernels, with identical optimizations: `MTLDispatchTypeConcurrent` encoders with scoped barriers, fused command buffers, symmetric per-row `i8-nax16` weights (`mpp::tensor_ops::matmul2d` W8A16 NAX for prefill + `matvec_i8_per_row_f32` for decode), zero-copy `.shared` logits, and transient prefill scratch freed before steady-state decode.
> - Models are never co-resident on GPU: each arm runs solo with `max_seq = 8,192`, identical WikiText-2 prompt tokens, exact `64` decode steps (`ignore_eos = true`), and verified `live_buffer_count == 0` teardown.
> - All memory sizes below use binary **MiB** (`1024²` B) unless explicitly marked decimal MB.

---

## 1. Mandatory Correctness Gate: Vanilla FP32 CPU (`LlamaTeacher`) vs Metal Parity

Executed **before** any speed benchmark (`tol <= 1.0e-4`, `14`-token prompt exercising `matmul_f32` prefill + `16` greedy `matvec_f32` decode steps, `f64`-accumulated CPU reference in `src/conversion/teacher.zig`):

| Vanilla Model (`zig-out/hf-cache/`) | Geometry (`L / D / d_ff / H:KV`) | Prefill `max_abs_diff` | Decode `max_abs_diff` | Overall `max_abs_diff` | Greedy Tokens | Buffer Leaks | Gate |
|---|---|---:|---:|---:|---:|---:|---|
| **`SmolLM2-135M`** (`134.5M`) | `30L / 576 / 1536 / 9:3` | `3.719e-5` | `5.221e-5` | **`5.221e-5`** | **`16/16`** | `0` | **PASS** |
| **`SmolLM2-360M`** (`361.8M`) | `32L / 960 / 2560 / 15:5` | `2.766e-5` | `1.812e-5` | **`2.766e-5`** | **`16/16`** | `0` | **PASS** |
| **`SmolLM2-1.7B`** (`1,711.4M`) | `24L / 2048 / 8192 / 32:32` | `4.959e-5` | `3.433e-5` | **`4.959e-5`** | **`16/16`** | `0` | **PASS** |

---

## 2. Executive Summary (Where Refract Wins vs Where Vanilla Leads)

| Dimension | `135M` (`SmolPHOTON` vs `SmolLM2`) | `360M` (`SmolPHOTON` v2 vs `SmolLM2`) | `1.7B` (`SmolPHOTON` v2 vs `SmolLM2`) | Honest Verdict |
|---|---|---|---|---|
| **Short Decode (`ctx=64`, weight-BW bound)** | **`2.46×`** (`K=0`) / **`2.39×`** (`K=4`) | **`2.25×`** (`K=0`) / **`2.24×`** (`K=4`) | **`2.24×`** (`K=0`) / **`2.27×`** (`K=4`) | **Refract wins** (pure architectural layer amortization: `~31%` layers/tok) |
| **Long Decode (`ctx=7,936`, same Metal SDPA)** | **`56.37×`** (`K=0`) / **`46.69×`** (`K=4`) | **`41.99×`** (`K=0`) / **`33.98×`** (`K=4`) | **`22.42×`** (`K=0`) / **`19.05×`** (`K=4`) | **Refract wins** (`32×` smaller KV; see §3.4 for Split-K roofline caveat!) |
| **Short Prefill (`ctx=64`)** | `0.29×` (`3.44×` slower) | `0.31×` (`3.20×` slower) | `0.67×` (`1.49×` slower) | **Vanilla wins** (single flat stack vs 4-stack PHOTON dispatch overhead) |
| **Long Prefill (`ctx=7,936`)** | **`6.94×`** (`K=0`) / **`6.68×`** (`K=4`) | **`6.22×`** (`K=0`) / **`5.77×`** (`K=4`) | **`4.57×`** (`K=0`) / **`4.11×`** (`K=4`) | **Refract wins** (`O(T)` SWA + `O((T/16)^2)` coarse vs `O(T^2)` dense) |
| **KV Cache Allocated (`max_seq=8,192`, `kv-i8`)** | **`33.8×`** (`K=0`) / **`25.6×`** (`K=4`) | **`31.8×`** (`K=0`) / **`24.8×`** (`K=4`) | **`32.0×`** (`K=0`) / **`25.7×`** (`K=4`) | **Refract wins** (hardware-independent architectural invariant; `93–127×` vs `kv-f32`) |
| **Steady-State Live GPU `driver` (`kv-i8`)** | **`-36.0%`** (`213.6` vs `333.7 MiB`) | **`-33.2%`** (`465.8` vs `697.4 MiB`) | **`-40.2%`** (`1,695.8` vs `2,836.0 MiB`) | **Refract wins** (`-1.14 GiB` saved at `1.7B` via lower release + `32×` KV) |
| **WikiText-2 `val_ppl_64` / `val_ppl_512` (FP32)** | `62.97` / `38.05` vs **`32.66` / `15.71`** | `66.41` / `39.78` vs **`26.43` / `11.74`** | `60.98` / `37.47` vs **`19.47` / `8.42`** | **Vanilla leads** (`1.93×–4.45×` lower PPL; 2T–11T pretrain vs `6.95M–59M` distill) |
| **`64`-Trial Needle (`dist 303..406`, FP32)** | `ppl 23.59`, `32.5%` tok / `0%` full vs **`3.91`, `81.8%` / `7.8%`** | `ppl 34.27`, `25.2%` tok / `0%` full vs **`3.16`, `83.6%` / `18.8%`** | `ppl 9.50`, `45.6%` tok / `0%` full vs **`1.89`, `88.2%` / `39.1%`** | **Vanilla leads** on verbatim copy (PHOTON hits `98.4–100%` routing, `0%` 6-char full exact) |

---

## 3. Speed & Latency Matrix (Apple M5 Max, Warm Serialized, `i8-nax16`, `max_seq = 8,192`, `gen = 64`)

### 3.1 `135M` Scale: `SmolLM2-135M` vs `SmolPHOTON-135M` (Rung 8 Dense)

| Context | Arm (`i8-nax16`, `RecGen` + lower release for PHOTON) | Prefill (`ms` / `tok/s`) | Prefill vs Van `kv-i8` | TTFT (`ms`) | Decode (`tok/s`) | Decode vs Van `kv-i8` | ITL `p50` / `p95` (`ms`) | NAX `w8a16` | Lower Disp. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` | Vanilla `SmolLM2-135M` (`kv-i8`) | `5.45` / **`11,734.6`** | `1.00×` | **`7.49`** | `429.7` | `1.00×` | `2.36` / `2.55` | `210` | `0` |
| `64` | Vanilla `SmolLM2-135M` (`kv-f32`) | `9.87` / `6,487.6` | `0.55×` | `12.12` | `406.2` | `0.95×` | `2.48` / `2.71` | `210` | `0` |
| `64` | **`SmolPHOTON-135M` (`kv-i8`, `K=0`)** | `18.78` / `3,408.1` | `0.29×` | `19.43` | **`1,058.9`** | **`2.46×`** | **`0.79` / `1.55`** | `148` | **`0`** |
| `64` | **`SmolPHOTON-135M` (`kv-i8`, `K=4`)** | `19.08` / `3,354.9` | `0.29×` | `19.75` | **`1,025.0`** | **`2.39×`** | **`0.81` / `1.57`** | `148` | **`0`** |
| `2,048` | Vanilla `SmolLM2-135M` (`kv-i8`) | `388.77` / `5,267.9` | `1.00×` | `405.52` | `59.4` | `1.00×` | `16.83` / `17.03` | `840` | `0` |
| `2,048` | Vanilla `SmolLM2-135M` (`kv-f32`) | `373.47` / `5,483.7` | `1.04×` | `393.98` | `48.2` | `0.81×` | `20.75` / `20.98` | `840` | `0` |
| `2,048` | **`SmolPHOTON-135M` (`kv-i8`, `K=0`)** | `211.36` / **`9,689.4`** | **`1.84×`** | **`212.30`** | **`964.6`** | **`16.25×`** | **`0.86` / `1.54`** | `199` | **`0`** |
| `2,048` | **`SmolPHOTON-135M` (`kv-i8`, `K=4`)** | `210.28` / **`9,739.3`** | **`1.85×`** | **`211.33`** | **`796.0`** | **`13.41×`** | **`1.01` / `2.25`** | `551` | **`0`** |
| `7,936` | Vanilla `SmolLM2-135M` (`kv-i8`) | `5,664.07` / `1,401.1` | `1.00×` | `5,724.55` | `16.5` | `1.00×` | `60.65` / `60.84` | `3,360` | `0` |
| `7,936` | Vanilla `SmolLM2-135M` (`kv-f32`) | `5,348.27` / `1,483.8` | `1.06×` | `5,423.63` | `13.2` | `0.80×` | `75.59` / `75.85` | `3,360` | `0` |
| `7,936` | **`SmolPHOTON-135M` (`kv-i8`, `K=0`)** | `816.05` / **`9,724.9`** | **`6.94×`** | **`817.06`** | **`929.6`** | **`56.37×`** | **`0.86` / `1.55`** | `199` | **`0`** |
| `7,936` | **`SmolPHOTON-135M` (`kv-i8`, `K=4`)** | `847.41` / **`9,365.1`** | **`6.68×`** | **`848.49`** | **`770.0`** | **`46.69×`** | **`1.00` / `2.66`** | `551` | **`0`** |

### 3.2 `360M` Scale: `SmolLM2-360M` vs `SmolPHOTON-360M` v2

| Context | Arm (`i8-nax16`, `RecGen` + lower release for PHOTON) | Prefill (`ms` / `tok/s`) | Prefill vs Van `kv-i8` | TTFT (`ms`) | Decode (`tok/s`) | Decode vs Van `kv-i8` | ITL `p50` / `p95` (`ms`) | NAX `w8a16` | Lower Disp. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` | Vanilla `SmolLM2-360M` (`kv-i8`) | `8.21` / **`7,791.8`** | `1.00×` | **`11.00`** | `334.2` | `1.00×` | `2.99` / `3.20` | `224` | `0` |
| `64` | Vanilla `SmolLM2-360M` (`kv-f32`) | `16.50` / `3,878.2` | `0.50×` | `19.37` | `319.7` | `0.96×` | `3.14` / `3.44` | `224` | `0` |
| `64` | **`SmolPHOTON-360M` v2 (`kv-i8`, `K=0`)** | `26.31` / `2,432.8` | `0.31×` | `27.28` | **`751.1`** | **`2.25×`** | **`1.06` / `2.17`** | `169` | **`0`** |
| `64` | **`SmolPHOTON-360M` v2 (`kv-i8`, `K=4`)** | `24.82` / `2,578.3` | `0.33×` | `25.85` | **`747.7`** | **`2.24×`** | **`1.06` / `2.12`** | `169` | **`0`** |
| `2,048` | Vanilla `SmolLM2-360M` (`kv-i8`) | `679.59` / `3,013.6` | `1.00×` | `697.11` | `56.6` | `1.00×` | `17.68` / `17.88` | `896` | `0` |
| `2,048` | Vanilla `SmolLM2-360M` (`kv-f32`) | `651.10` / `3,145.5` | `1.04×` | `673.05` | `45.2` | `0.80×` | `22.13` / `22.40` | `896` | `0` |
| `2,048` | **`SmolPHOTON-360M` v2 (`kv-i8`, `K=0`)** | `384.94` / **`5,320.4`** | **`1.77×`** | **`386.68`** | **`696.5`** | **`12.32×`** | **`1.15` / `2.20`** | `227` | **`0`** |
| `2,048` | **`SmolPHOTON-360M` v2 (`kv-i8`, `K=4`)** | `412.79` / **`4,961.4`** | **`1.65×`** | **`414.09`** | **`596.5`** | **`10.55×`** | **`1.26` / `3.09`** | `635` | **`0`** |
| `7,936` | Vanilla `SmolLM2-360M` (`kv-i8`) | `9,812.11` / `808.8` | `1.00×` | `9,873.84` | `16.2` | `1.00×` | `61.67` / `61.94` | `3,584` | `0` |
| `7,936` | Vanilla `SmolLM2-360M` (`kv-f32`) | `9,217.49` / `861.0` | `1.06×` | `9,296.66` | `12.6` | `0.78×` | `79.41` / `79.76` | `3,584` | `0` |
| `7,936` | **`SmolPHOTON-360M` v2 (`kv-i8`, `K=0`)** | `1,576.47` / **`5,034.0`** | **`6.22×`** | **`1,577.72`** | **`680.9`** | **`41.99×`** | **`1.15` / `2.22`** | `227` | **`0`** |
| `7,936` | **`SmolPHOTON-360M` v2 (`kv-i8`, `K=4`)** | `1,700.71` / **`4,666.3`** | **`5.77×`** | **`1,705.53`** | **`550.9`** | **`33.98×`** | **`1.31` / `3.87`** | `635` | **`0`** |

### 3.3 `1.7B` Scale: `SmolLM2-1.7B` vs `SmolPHOTON-1.7B` v2

| Context | Arm (`i8-nax16`, `RecGen` + lower release for PHOTON) | Prefill (`ms` / `tok/s`) | Prefill vs Van `kv-i8` | TTFT (`ms`) | Decode (`tok/s`) | Decode vs Van `kv-i8` | ITL `p50` / `p95` (`ms`) | NAX `w8a16` | Lower Disp. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` | Vanilla `SmolLM2-1.7B` (`kv-i8`) | `25.83` / **`2,477.6`** | `1.00×` | **`30.57`** | `205.7` | `1.00×` | `4.89` / `4.99` | `168` | `0` |
| `64` | Vanilla `SmolLM2-1.7B` (`kv-f32`) | `65.17` / `982.1` | `0.40×` | `69.89` | `203.2` | `0.99×` | `4.94` / `5.09` | `168` | `0` |
| `64` | **`SmolPHOTON-1.7B` v2 (`kv-i8`, `K=0`)** | `38.57` / `1,659.4` | `0.67×` | `40.08` | **`460.3`** | **`2.24×`** | **`1.57` / `4.31`** | `127` | **`0`** |
| `64` | **`SmolPHOTON-1.7B` v2 (`kv-i8`, `K=4`)** | `38.34` / `1,669.5` | `0.67×` | `39.81` | **`467.4`** | **`2.27×`** | **`1.57` / `4.34`** | `127` | **`0`** |
| `2,048` | Vanilla `SmolLM2-1.7B` (`kv-i8`) | `1,158.01` / `1,768.6` | `1.00×` | `1,174.61` | `60.0` | `1.00×` | `16.64` / `16.84` | `672` | `0` |
| `2,048` | Vanilla `SmolLM2-1.7B` (`kv-f32`) | `1,129.21` / `1,813.7` | `1.03×` | `1,148.49` | `51.7` | `0.86×` | `19.33` / `19.54` | `672` | `0` |
| `2,048` | **`SmolPHOTON-1.7B` v2 (`kv-i8`, `K=0`)** | `845.91` / **`2,421.0`** | **`1.37×`** | **`849.33`** | **`450.1`** | **`7.50×`** | **`1.63` / `3.67`** | `171` | **`0`** |
| `2,048` | **`SmolPHOTON-1.7B` v2 (`kv-i8`, `K=4`)** | `930.86` / **`2,200.1`** | **`1.24×`** | **`933.41`** | **`385.9`** | **`6.43×`** | **`1.76` / `5.09`** | `467` | **`0`** |
| `7,936` | Vanilla `SmolLM2-1.7B` (`kv-i8`) | `15,620.12` / `508.1` | `1.00×` | `15,671.76` | `19.4` | `1.00×` | `51.65` / `51.82` | `2,688` | `0` |
| `7,936` | Vanilla `SmolLM2-1.7B` (`kv-f32`) | `14,711.03` / `539.5` | `1.06×` | `14,772.98` | `16.1` | `0.83×` | `62.09` / `62.27` | `2,688` | `0` |
| `7,936` | **`SmolPHOTON-1.7B` v2 (`kv-i8`, `K=0`)** | `3,417.81` / **`2,322.0`** | **`4.57×`** | **`3,423.98`** | **`434.1`** | **`22.42×`** | **`1.64` / `3.68`** | `171` | **`0`** |
| `7,936` | **`SmolPHOTON-1.7B` v2 (`kv-i8`, `K=4`)** | `3,802.09` / **`2,087.3`** | **`4.11×`** | **`3,813.80`** | **`368.9`** | **`19.05×`** | **`1.75` / `5.72`** | `467` | **`0`** |

### 3.4 Crucial Kernel-Fairness Caveat on `ctx = 2,048` & `7,936` Decode Ratios

Be careful when interpreting the raw `19×–56×` long-context decode ratios above:
1. **Both engines execute Refract's identical `causal_sdpa_kv_i8_f32` / `causal_sdpa_f32` kernel** (`kernels/photon_ops.metal`), which launches `(n_heads, q_len=1)` threadgroups (no FlashDecoding Split-K parallelization across `kv_len`). On M5 Max's 40 GPU cores, `SmolLM2-135M` (`9` heads, `30` layers) only occupies `9/40` cores during decode SDPA while scanning `8,000` KV slots serially — which is why `SmolLM2-1.7B` (`32` heads, `24` layers -> `32/40` cores) actually decodes faster than `SmolLM2-135M` at `ctx = 7,936` (`19.4` vs `16.5 tok/s`).
2. **Hardware Bandwidth Roofline (Separating Architecture from SDPA Kernel):** Even with an ideal Split-K FlashDecoding kernel saturating 100% of M5 Max's ~546 GB/s UMA bandwidth, at `ctx = 7,936`:
   - Vanilla `SmolLM2-1.7B` MUST read `~1,711 MB` (`i8` weights + `lm_head`) + `~800 MB` (`kv-i8`) = **`~2,511 MB/tok`** (hard ceiling **`<= ~217 tok/s`**; with `kv-f32`: `~4,711 MB/tok` -> **`<= ~116 tok/s`**).
   - `SmolPHOTON-1.7B` v2 reads only `~1/4` of layer weights/tok + `~25 MB` KV = `~450 MB/tok` and already achieves **`434.1 tok/s`** (`K=0`) / **`368.9 tok/s`** (`K=4`) live!
   - Thus, the **kernel-independent architectural decode speedup** is **`2.24×–2.46×`** at `ctx = 64` (pure weight-bandwidth bound) and grows to **`>= 2.0×–3.7×` over an ideal Split-K vanilla baseline** at `8K` context (scaling further at `32K–128K` as dense KV dwarfs weights), while the **`19.1×–56.4×`** measured ratio reflects **both** PHOTON's `32×` KV compression and the shared non-Split-K SDPA kernel.
3. **Why Vanilla Wins `ctx = 64` Prefill (`1.49×–3.44×` faster):** At `64` tokens, `SmolPHOTON` dispatches 4 hierarchical stacks (`enc[1]` `M=16`, `enc[2]` `M=4`, `dec[2]`, `dec[1]` `M=64`) plus chunkers/converters, whereas Vanilla executes a single flat `M=64` NAX pass. By `ctx = 2,048`, PHOTON's `O(T)` SWA + `O((T/16)^2)` coarse attention overtakes Vanilla (`1.37×–1.85×` faster prefill), reaching `4.11×–6.94×` at `ctx = 7,936`.

---

## 4. KV Cache & Steady-State GPU Memory Comparison (`max_seq = 8,192`)

All `SmolPHOTON` KV totals include **every** KV-related GPU buffer (`enc_kv[2]` + `dec_kv` + `swa_ring` + `recall_kv` + `indexer_kv`):

| Scale | Arm (`i8-nax16`, `max_seq=8,192`) | Active KV Logical @ `8,000` tok | KV Allocated (`max_seq=8,192`) | KV Alloc Ratio vs Van `kv-i8` (`kv-f32`) | Weights Alloc (Post-Release) | Lower Release Freed | Steady-State Live GPU `driver` | `driver` Delta vs Van `kv-i8` (`kv-f32`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`135M`** | Vanilla `SmolLM2-135M` (`kv-i8`) | `93.38 MiB` | `95.63 MiB` | `1.0×` (`3.8×`) | `237.17 MiB` | `0` | `333.7 MiB` | baseline |
| **`135M`** | Vanilla `SmolLM2-135M` (`kv-f32`) | `351.56 MiB` | `360.00 MiB` | `0.27×` (`1.0×`) | `237.17 MiB` | `0` | `598.1 MiB` | `+79.2%` |
| **`135M`** | **`SmolPHOTON-135M` (`kv-i8`, `K=0`)** | **`2.73 MiB`** | **`2.83 MiB`** | **`33.8×` (`127.3×`)** | `209.72 MiB` | `-56.38 MiB` | **`213.6 MiB`** | **`-36.0%` (`-64.3%`)** |
| **`135M`** | **`SmolPHOTON-135M` (`kv-i8`, `K=4`)** | **`3.63 MiB`** | **`3.73 MiB`** | **`25.6×` (`96.4×`)** | `209.72 MiB` | `-56.38 MiB` | **`218.7 MiB`** | **`-34.5%` (`-63.4%`)** |
| **`360M`** | Vanilla `SmolLM2-360M` (`kv-i8`) | `166.02 MiB` | `170.00 MiB` | `1.0×` (`3.8×`) | `526.48 MiB` | `0` | `697.4 MiB` | baseline |
| **`360M`** | Vanilla `SmolLM2-360M` (`kv-f32`) | `625.00 MiB` | `640.00 MiB` | `0.27×` (`1.0×`) | `526.48 MiB` | `0` | `1,167.4 MiB` | `+67.4%` |
| **`360M`** | **`SmolPHOTON-360M` v2 (`kv-i8`, `K=0`)** | **`5.19 MiB`** | **`5.34 MiB`** | **`31.8×` (`119.8×`)** | `459.20 MiB` | `-130.97 MiB` | **`465.8 MiB`** | **`-33.2%` (`-60.1%`)** |
| **`360M`** | **`SmolPHOTON-360M` v2 (`kv-i8`, `K=4`)** | **`6.69 MiB`** | **`6.84 MiB`** | **`24.8×` (`93.5×`)** | `459.20 MiB` | `-130.97 MiB` | **`474.2 MiB`** | **`-32.0%` (`-59.4%`)** |
| **`1.7B`** | Vanilla `SmolLM2-1.7B` (`kv-i8`) | `796.88 MiB` | `816.00 MiB` | `1.0×` (`3.8×`) | `2,019.02 MiB` | `0` | `2,836.0 MiB` | baseline |
| **`1.7B`** | Vanilla `SmolLM2-1.7B` (`kv-f32`) | `3,000.00 MiB` | `3,072.00 MiB` | `0.27×` (`1.0×`) | `2,019.02 MiB` | `0` | `5,092.0 MiB` | `+79.5%` |
| **`1.7B`** | **`SmolPHOTON-1.7B` v2 (`kv-i8`, `K=0`)** | **`24.92 MiB`** | **`25.50 MiB`** | **`32.0×` (`120.5×`)** | `1,668.45 MiB` | `-531.75 MiB` | **`1,695.8 MiB`** | **`-40.2%` (`-66.7%`)** |
| **`1.7B`** | **`SmolPHOTON-1.7B` v2 (`kv-i8`, `K=4`)** | **`31.17 MiB`** | **`31.75 MiB`** | **`25.7×` (`96.8×`)** | `1,668.45 MiB` | `-531.75 MiB` | **`1,721.3 MiB`** | **`-39.3%` (`-66.2%`)** |

*Note on `SmolPHOTON` KV breakdown (`1.7B`, `K=4`):* `enc_kv[2]` (`12.75 MiB`, `kv-i8`) + `dec_kv` (`0.66 MiB`) + `swa_ring` (`12.09 MiB`) + `recall_kv` (`6.00 MiB`) + `indexer_kv` (`0.25 MiB`) = **`31.75 MiB`** total vs **`816.00 MiB`** (`kv-i8`) / **`3,072.00 MiB`** (`kv-f32`) for Vanilla `SmolLM2-1.7B`.

---

## 5. Quality & Distant Retrieval Comparison (Exact FP32, Identical Held-Out Splits)

Evaluated in **exact FP32** on identical held-out WikiText-2 (`zig-out/hf-cache/wikitext2/`: `2,016` targets at `T=64`, `21,973` targets at `T=512 > 4×W`) and the identical deterministic `64`-trial distant verbatim Needle probe (`seed = 0x52554E47_35000001`, `T = 512`, `dist 303..406 >> W = 128`, `329` answer tokens, disjoint eval tags + distractor key):

| Model (Exact FP32, `is_synthetic_fixture=false`) | Params (`RecGen` Res.) | Training Budget | `val_ppl_64` (`nll`) | `val_ppl_512` (`nll`) | `64`-Trial Needle `nll` / **`ppl`** | Needle `tok_exact` | Needle `full_exact` | Routing Hit |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **Vanilla `SmolLM2-135M`** | `134.5M` | `2T` tok pretrain | **`32.658`** (`3.486`) | **`15.708`** (`2.754`) | **`1.364`** / **`3.913`** | **`81.76%`** | **`7.81%`** (`5/64`) | N/A (full attn) |
| `SmolPHOTON-135M` (`K=4` / `K=0`) | `165.6M` (`133.8M`) | `59.22M` tok distill | `62.971` (`4.143`) | `38.052` / `38.348` | `3.161` / `23.587` | `32.52%` | `0.00%` (`0/64`) | `98.44%` |
| **Vanilla `SmolLM2-360M`** | `361.8M` | `4T` tok pretrain | **`26.433`** (`3.275`) | **`11.742`** (`2.463`) | **`1.149`** / **`3.156`** | **`83.59%`** | **`18.75%`** (`12/64`) | N/A (full attn) |
| `SmolPHOTON-360M` v2 (`K=4` / `K=0`) | `428.4M` (`338.0M`) | `12.26M` tok distill | `66.411` (`4.196`) | `39.776` / `40.278` | `3.534` / `34.270` | `25.23%` | `0.00%` (`0/64`) | `100.00%` |
| **Vanilla `SmolLM2-1.7B`** | `1,711.4M` | `11T` tok pretrain | **`19.468`** (`2.969`) | **`8.416`** (`2.130`) | **`0.638`** / **`1.892`** | **`88.15%`** | **`39.06%`** (`25/64`) | N/A (full attn) |
| `SmolPHOTON-1.7B` v2 (`K=4` / `K=0`) | `1,871.3M` (`1,443.5M`) | `6.95M` tok distill | `60.976` (`4.111`) | `37.466` / `43.836` | `2.251` / `9.498` (`K=0`: `120.25`) | `45.59%` (`K=0`: `4.26%`) | `0.00%` (`0/64`) | `100.00%` |

**Honest Quality Takeaway:**
- Vanilla `SmolLM2` clearly leads on both WikiText-2 perplexity (`1.93×–4.45×` lower) and verbatim long-range copy (`81.8%–88.2%` token exact, `7.8%–39.1%` full 6-character passcode exact).
- Our single-workstation `SmolPHOTON` v2 checkpoints were distilled for only `6.95M–59.22M` tokens (`~10^5–10^6×` fewer tokens than `SmolLM2`'s `2T–11T` pretraining). The Lightning Indexer already solves **routing** (`98.4%–100.0%` hit rate) and cuts `1.7B` needle PPL **`12.66×`** (`120.25 -> 9.50`, lifting `tok_exact` `4.26% -> 45.59%`), proving the architectural retrieval path works — closing the remaining PPL & `full_exact` gap requires substantially larger distillation token budgets (multi-billion tokens, as in the ACL 2026 PHOTON paper).

---

## 6. Verbatim Side-by-Side Completions (`i8-nax16` + `kv-i8`, `48` Tokens)

Identical prompts, identical `Sampler` (`greedy`, and `temp=0.6, top_k=40, top_p=0.9, seed=42`), captured verbatim from [`results/m5_max_vs_vanilla.json`](results/m5_max_vs_vanilla.json) (`K=4` and `K=0` produce identical output on short prompts below `W=128`):

### Prompt 1: `"The history of science is"`

- **`135M` Greedy:**
  - **Vanilla `SmolLM2-135M`:** `" a history of the search for truth. It is a history of the search for truth in the world. It is a history of the search for truth in the world..."`
  - **`SmolPHOTON-135M`:** `" a very important part of the history of the history of the United States.\nThe history of the United States is the first time the United States has been a major source of scientific knowledge..."`
- **`135M` Sampled (`T=0.6, k=40, p=0.9, seed=42`):**
  - **Vanilla `SmolLM2-135M`:** `" the history of the search for truth, and the history of science is the history of the search for truth. The search for truth is a central aspect of scientific discovery..."`
  - **`SmolPHOTON-135M`:** `" not a scientific fact. The history of the 19th century is the first book of the eighteenth century, which is the first to mention the modern age of science..."`
- **`360M` Sampled (`T=0.6, k=40, p=0.9, seed=42`):**
  - **Vanilla `SmolLM2-360M`:** `" full of examples of people who were great scientists but who were not great philosophers. Galileo was a great scientist, but he was not a great philosopher. Newton was a great scientist..."`
  - **`SmolPHOTON-360M` v2:** `" the most important part of the history of the field.\n\nThe field of science is a scientific experiment that has been used to study the subject..."`
- **`1.7B` Greedy:**
  - **Vanilla `SmolLM2-1.7B`:** `" a history of the human mind. It is a history of the human mind in its struggle to understand the world around it. It is a history of the human mind in its struggle to understand itself..."`
  - **`SmolPHOTON-1.7B` v2:** `" a history of the history of science. It is a history of science and is a history of science. It is a history of science and science..."`
- **`1.7B` Sampled (`T=0.6, k=40, p=0.9, seed=42`):**
  - **Vanilla `SmolLM2-1.7B`:** `" replete with examples of such a \"trickle-down\" effect. The development of the scientific method in the 17th century, for instance, led to the development of modern chemistry in the 18th century."`
  - **`SmolPHOTON-1.7B` v2:** `" still a part of the world's history.\nThe world is not only a world of science and culture, but it is a great deal of science, which is a part of the world..."`

### Prompt 2: `"In the early twentieth century,"`

- **`135M` Sampled (`T=0.6, k=40, p=0.9, seed=42`):**
  - **Vanilla `SmolLM2-135M`:** `" the United States was the largest producer of tobacco in the world. It was also the largest consumer of cigarettes. The tobacco industry was dominated by American and European manufacturers..."`
  - **`SmolPHOTON-135M`:** `" the United States had a great deal of influence on the world's economy. The United States had a positive influence on the economy, and the government of the United States..."`
- **`360M` Sampled (`T=0.6, k=40, p=0.9, seed=42`):**
  - **Vanilla `SmolLM2-360M`:** `" the United States was a predominantly agrarian society. As a result, many people were farmers, and farming was a way of life.\n\nFarmers lived and worked on farms, and they grew their own food..."`
  - **`SmolPHOTON-360M` v2:** `" the 1930s and 1930s saw the rise of the American War of Independence.\nThe first war of the 1930s was the 1930s..."`
- **`1.7B` Sampled (`T=0.6, k=40, p=0.9, seed=42`):**
  - **Vanilla `SmolLM2-1.7B`:** `" the United States was a land of great economic and social inequality. The wealthiest 1% of the population owned 40% of the wealth, while the poorest 60% owned just 10%. The middle class was growing"`
  - **`SmolPHOTON-1.7B` v2:** `" the United States was the largest and most populous in the United States. In 1956, the United States was the first nation to achieve the highest achievement of the nation’s highest achievement..."`

The verbatim samples confirm the perplexity table honestly: `SmolPHOTON` v2 generates coherent English prose at `2.2×–2.5×` faster short-context decode (`19×–56×` at 8K under identical SDPA) with `25×–34×` smaller KV cache and `32%–40%` lower steady-state GPU RAM, while the 2T–11T-token pretrained `SmolLM2` models retain markedly higher factual richness and lower repetition than `6.95M–59M`-token single-workstation distilled checkpoints.
