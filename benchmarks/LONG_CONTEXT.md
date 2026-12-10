# Refract Long-Context Scaling & Split-K FlashDecoding Benchmark (`64 → 64K` + `c = 1..8` Concurrency)

**Hardware:** Apple M5 Max (`Apple10`, Metal 4, `107.52 GiB` recommended max working set, `80.64 GiB` max single `MTLBuffer`)  
**Toolchain:** Pure Zig `0.17.1` + Metal 4 (`-std=metal4.0`, Mach-O `minos 26.0`, `-Doptimize=ReleaseFast`) + native Apple frameworks only  
**Raw JSON:** [m5_max_longctx_splitk.json](results/m5_max_longctx_splitk.json) (`is_synthetic_fixture = false`, `live_buffers_at_teardown = 0`)  
**`SmolPHOTON-3B` (`1K–16K` NIAH + `32K` Speed + Live Serving PoC):** [SMOLLM3_3B.md](SMOLLM3_3B.md) / [m5_max_smollm3_3b.json](results/m5_max_smollm3_3b.json)  
**Reproduce:** `zig build bench -Doptimize=ReleaseFast -- --longctx --json benchmarks/results/m5_max_longctx_splitk.json`

> **Scope & Fairness Notice:**
> - **Strict Shared-Kernel Fairness:** Both **Refract (`SmolPHOTON` v2)** and the benchmark-only flat **Vanilla `SmolLM2`** runner (`benchmarks/vanilla_metal.zig`, strictly excluded from `src/cli.zig` and the production `refract` binary) execute the **exact same Metal 4 kernels** from `kernels/photon_ops.metal` & `kernels/photon_int8.metal`: M5 NAX `i8-nax16` weights, symmetric per-token-per-head `kv-i8` cache, shared **Two-Pass Split-K FlashDecoding** (`q_len == 1`, `kv_len >= 512`), and shared **`simdgroup_float8x8` FlashAttention-2 INT8-KV prefill** (`q_len >= 16`, `head_dim <= 64`).
> - **`>8K` Context Disclaimer:** `SmolLM2-135M/360M/1.7B` are natively pretrained up to an **`8,192`-token** RoPE window. Context points `16,320` (`16K`), `32,704` (`32K`), and `65,472` (`64K`) measure strictly **hardware speed and memory scaling** (deterministic tiled WikiText-2 validation stream); real long-context quality and retrieval benchmarks up to `8K` follow in Tier 2.

---

## 1. Shared Two-Pass Split-K FlashDecoding & Mandatory Parity Gate

In our earlier `8K` benchmark ([VS_VANILLA.md](VS_VANILLA.md)), single-pass `causal_sdpa_kv_i8_f32` launched only `n_heads` threadgroups (`9` for `135M`, `15` for `360M`, `32` for `1.7B`) during `q_len == 1` decode, leaving Apple M5 Max's `40` GPU cores severely under-utilized at long KV lengths (`16.5 / 16.2 / 19.4 tok/s` at `ctx = 7,936`).

We implemented exact numerically stable **Two-Pass Split-K FlashDecoding** in `kernels/photon_ops.metal` (`causal_sdpa_splitk_part_f32`, `causal_sdpa_splitk_kv_i8_part_f32`, `causal_sdpa_splitk_reduce_f32`), automatically activating for `q_len == 1` whenever `kv_len >= 512` (`SPLITK_MIN_KV_LEN = 512`, dynamic `S = clamp(ceil(kv_len / 256), 2, 64)` targeting `n_heads * S >= 40` GPU cores) in **both** `MetalSession` (`src/metal/photon_runtime.zig`, accelerating `enc[2]` coarse attention at `>= 8K`) and `VanillaMetalSession` (`benchmarks/vanilla_metal.zig`). We also added a shared **`simdgroup_float8x8` FlashAttention-2 INT8-KV prefill kernel** (`causal_sdpa_kv_i8_prefill_mma_f32`, `BQ=32, BK=32`, 32x KV DRAM reuse in 20 KiB threadgroup SRAM) used equally by both engines.

### 1.1 Split-K-Active Mandatory FP32 CPU-vs-Metal Parity Gate (`prompt = 520`, `16` Greedy Tokens)

Using a `520`-token prompt (`kv_len = 520..534 >= 512`) guarantees Split-K fires on **every single decode layer** (`15 * n_layers` dispatches):

| Vanilla Model | Prompt Tokens | Prefill Max Abs Diff | Decode Max Abs Diff | Overall Max Abs Diff (`<= 1e-4`) | Greedy Tokens Matched | Split-K Dispatches | Live Buffer Leaks | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`SmolLM2-135M`** | `520` | `3.004e-5` | `2.289e-5` | **`3.004e-5`** | **`16 / 16`** | `450` (`15 × 30L`) | `0` | **PASS** |
| **`SmolLM2-360M`** | `520` | `2.503e-5` | `2.670e-5` | **`2.670e-5`** | **`16 / 16`** | `480` (`15 × 32L`) | `0` | **PASS** |
| **`SmolLM2-1.7B`** | `520` | `3.910e-5` | `4.578e-5` | **`4.578e-5`** | **`16 / 16`** | `360` (`15 × 24L`) | `0` | **PASS** |

### 1.2 Vanilla `SmolLM2` Before vs After Split-K + Tiled Prefill (`i8-nax16` + `kv-i8`, `max_seq = 8,192`)

| Scale | Context (`ctx`) | Decode Before ([VS_VANILLA.md](VS_VANILLA.md)) | Decode After (**Split-K**) | **Split-K Decode Speedup** | Prefill Before | Prefill After (**MMA FA-2**) | **Prefill Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`135M`** | `2,048` | `59.4 tok/s` | **`310.7 tok/s`** | **`5.23×`** | `5,269 tok/s` | **`12,231 tok/s`** | **`2.32×`** |
| **`135M`** | `7,936` | `16.5 tok/s` | **`270.6 tok/s`** | **`16.40×`** | `1,401 tok/s` | **`3,690 tok/s`** | **`2.63×`** |
| **`360M`** | `2,048` | `56.6 tok/s` | **`249.4 tok/s`** | **`4.41×`** | `3,121 tok/s` | **`6,541 tok/s`** | **`2.10×`** |
| **`360M`** | `7,936` | `16.2 tok/s` | **`159.4 tok/s`** | **`9.84×`** | `823 tok/s` | **`2,057 tok/s`** | **`2.50×`** |
| **`1.7B`** | `2,048` | `60.0 tok/s` | **`170.9 tok/s`** | **`2.85×`** | `1,859 tok/s` | **`3,497 tok/s`** | **`1.88×`** |
| **`1.7B`** | `7,936` | `19.4 tok/s` | **`104.6 tok/s`** | **`5.39×`** | `508 tok/s` | **`1,124 tok/s`** | **`2.21×`** |

---

## 2. Fair `64 → 64K` (`65,472`) Long-Context Speed & Memory Scaling (`i8-nax16` + `kv-i8`, `gen = 64`)

All runs are serialized warm on Apple M5 Max with `max_seq = max(8192, nextPow2(ctx + 64))` (`8,192` for `64/2,048/7,936`; `16,384` for `16,320`; `32,768` for `32,704`; `65,536` for `65,472`). `SmolPHOTON` v2 runs in `RecGen` with `--release-lower-encoders` (`0` lower-encoder decode dispatches across every row). `driver MiB` is live `[MTLDevice currentAllocatedSize]`.

### 2.1 `135M` Scale: Vanilla `SmolLM2-135M` (Split-K) vs `SmolPHOTON-135M` (Rung 8 Dense)

| Context (`max_seq`) | Engine / Arm | Prefill (`tok/s`) | TTFT (`ms`) | Decode (`tok/s`) | ITL `p50 / p95` (`ms`) | KV Alloc (`MiB`) | Live GPU `driver` (`MiB`) | Split-K Disp. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `64` (`8K`) | Vanilla `SmolLM2` | **`11,275.4`** | **`7.73`** | `418.3` | `2.33 / 2.58` | `95.63` | `333.9` | `0` |
| `64` (`8K`) | `SmolPHOTON` `K=0` | `3,339.9` | `19.84` | **`1,032.3`** (`2.47×`) | `0.81 / 1.56` | **`2.83`** (`33.8×`↓) | **`213.8`** | `0` |
| `64` (`8K`) | `SmolPHOTON` `K=4` | `3,767.8` | `17.67` | **`1,057.7`** (`2.53×`) | `0.77 / 1.48` | **`3.73`** (`25.6×`↓) | **`218.8`** | `0` |
| `2,048` (`8K`) | Vanilla `SmolLM2` | `12,231.3` | `170.76` | `310.7` | `3.22 / 3.27` | `95.63` | `333.9` | `1,920` |
| `2,048` (`8K`) | `SmolPHOTON` `K=0` | **`20,592.4`** (`1.68×`) | **`100.34`** | **`978.6`** (`3.15×`) | `0.85 / 1.52` | **`2.83`** (`33.8×`↓) | **`213.8`** | `0` |
| `2,048` (`8K`) | `SmolPHOTON` `K=4` | **`21,071.4`** (`1.72×`) | **`98.19`** | **`805.3`** (`2.59×`) | `0.98 / 2.29` | **`3.73`** (`25.6×`↓) | **`218.8`** | `0` |
| `7,936` (`8K`) | Vanilla `SmolLM2` | `3,689.7` | `2,154.75` | `270.6` | `3.69 / 3.76` | `95.63` | `333.9` | `1,920` |
| `7,936` (`8K`) | `SmolPHOTON` `K=0` | **`64,583.0`** (`17.50×`) | **`123.79`** | **`930.6`** (`3.44×`) | `0.86 / 1.55` | **`2.83`** (`33.8×`↓) | **`213.8`** | `0` |
| `7,936` (`8K`) | `SmolPHOTON` `K=4` | **`61,599.7`** (`16.70×`) | **`129.80`** | **`786.4`** (`2.91×`) | `0.97 / 2.67` | **`3.73`** (`25.6×`↓) | **`218.8`** | `0` |
| `16,320` (`16K`) | Vanilla `SmolLM2` | `1,840.1` | `8,875.20` | `168.7` | `5.93 / 5.98` | `191.25` | `429.5` | `1,920` |
| `16,320` (`16K`) | `SmolPHOTON` `K=0` | **`68,996.0`** (`37.50×`) | **`237.40`** | **`947.1`** (`5.61×`) | `0.88 / 1.55` | **`4.22`** (`45.3×`↓) | **`215.2`** | `28` |
| `16,320` (`16K`) | `SmolPHOTON` `K=4` | **`67,336.3`** (`36.59×`) | **`243.43`** | **`781.0`** (`4.63×`) | `1.02 / 2.38` | **`5.38`** (`35.5×`↓) | **`220.5`** | `28` |
| `32,704` (`32K`) | Vanilla `SmolLM2` | `936.3` | `34,937.26` | `106.4` | `9.38 / 9.55` | `382.50` | `620.7` | `1,920` |
| `32,704` (`32K`) | `SmolPHOTON` `K=0` | **`50,130.9`** (`53.54×`) | **`653.33`** | **`945.5`** (`8.89×`) | `0.87 / 1.56` | **`7.00`** (`54.6×`↓) | **`217.9`** | `28` |
| `32,704` (`32K`) | `SmolPHOTON` `K=4` | **`49,806.7`** (`53.20×`) | **`657.70`** | **`739.5`** (`6.95×`) | `1.05 / 2.67` | **`8.66`** (`44.2×`↓) | **`223.8`** | `28` |
| `65,472` (`64K`) | Vanilla `SmolLM2` | `470.6` | `139,133.94` | `61.1` | `16.35 / 16.46` | `765.00` | `1,003.2` | `1,920` |
| `65,472` (`64K`) | `SmolPHOTON` `K=0` | **`28,307.3`** (**`60.15×`**) | **`2,313.85`** | **`921.4`** (**`15.08×`**) | `0.88 / 1.60` | **`12.58`** (**`60.8×`↓**) | **`223.5`** (**`4.49×`↓**) | `28` |
| `65,472` (`64K`) | `SmolPHOTON` `K=4` | **`28,393.7`** (**`60.33×`**) | **`2,306.84`** | **`783.4`** (**`12.82×`**) | `0.99 / 2.57` | **`15.23`** (**`50.2×`↓**) | **`230.3`** (**`4.36×`↓**) | `28` |

### 2.2 `360M` Scale: Vanilla `SmolLM2-360M` (Split-K) vs `SmolPHOTON-360M` v2

| Context (`max_seq`) | Engine / Arm | Prefill (`tok/s`) | TTFT (`ms`) | Decode (`tok/s`) | ITL `p50 / p95` (`ms`) | KV Alloc (`MiB`) | Live GPU `driver` (`MiB`) | Split-K Disp. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `64` (`8K`) | Vanilla `SmolLM2` | **`6,945.1`** | **`11.96`** | `335.3` | `2.98 / 3.18` | `170.00` | `697.7` | `0` |
| `64` (`8K`) | `SmolPHOTON` `K=0` | `2,462.9` | `26.97` | **`766.8`** (`2.29×`) | `1.03 / 2.12` | **`5.34`** (`31.8×`↓) | **`466.0`** | `0` |
| `64` (`8K`) | `SmolPHOTON` `K=4` | `2,420.8` | `27.49` | **`757.6`** (`2.26×`) | `1.05 / 2.16` | **`6.84`** (`24.8×`↓) | **`474.5`** | `0` |
| `2,048` (`8K`) | Vanilla `SmolLM2` | `6,541.0` | `317.32` | `249.4` | `4.01 / 4.05` | `170.00` | `697.7` | `2,048` |
| `2,048` (`8K`) | `SmolPHOTON` `K=0` | **`9,973.9`** (`1.52×`) | **`206.49`** | **`703.0`** (`2.82×`) | `1.15 / 2.20` | **`5.34`** (`31.8×`↓) | **`466.0`** | `0` |
| `2,048` (`8K`) | `SmolPHOTON` `K=4` | **`9,653.4`** (`1.48×`) | **`213.52`** | **`577.6`** (`2.32×`) | `1.31 / 3.20` | **`6.84`** (`24.8×`↓) | **`474.5`** | `0` |
| `7,936` (`8K`) | Vanilla `SmolLM2` | `2,057.3` | `3,863.80` | `159.4` | `6.22 / 6.52` | `170.00` | `697.7` | `2,048` |
| `7,936` (`8K`) | `SmolPHOTON` `K=0` | **`29,706.7`** (`14.44×`) | **`268.37`** | **`673.1`** (`4.22×`) | `1.13 / 2.27` | **`5.34`** (`31.8×`↓) | **`466.0`** | `0` |
| `7,936` (`8K`) | `SmolPHOTON` `K=4` | **`28,622.9`** (`13.91×`) | **`278.52`** | **`567.3`** (`3.56×`) | `1.31 / 3.85` | **`6.84`** (`24.8×`↓) | **`474.5`** | `0` |
| `16,320` (`16K`) | Vanilla `SmolLM2` | `1,058.2` | `15,430.89` | `112.6` | `8.87 / 8.95` | `340.00` | `867.7` | `2,048` |
| `16,320` (`16K`) | `SmolPHOTON` `K=0` | **`34,414.7`** (`32.52×`) | **`475.39`** | **`698.1`** (`6.20×`) | `1.14 / 2.20` | **`8.00`** (`42.5×`↓) | **`468.7`** | `32` |
| `16,320` (`16K`) | `SmolPHOTON` `K=4` | **`33,762.1`** (`31.91×`) | **`484.73`** | **`580.8`** (`5.16×`) | `1.28 / 3.43` | **`9.75`** (`34.9×`↓) | **`477.4`** | `32` |
| `32,704` (`32K`) | Vanilla `SmolLM2` | `543.2` | `60,226.49` | `69.0` | `14.49 / 14.54` | `680.00` | `1,207.7` | `2,048` |
| `32,704` (`32K`) | `SmolPHOTON` `K=0` | **`25,905.8`** (`47.69×`) | **`1,263.67`** | **`700.9`** (`10.16×`) | `1.11 / 2.22` | **`13.31`** (`51.1×`↓) | **`474.0`** | `32` |
| `32,704` (`32K`) | `SmolPHOTON` `K=4` | **`25,663.9`** (`47.25×`) | **`1,275.58`** | **`577.9`** (`8.38×`) | `1.30 / 3.38` | **`15.56`** (`43.7×`↓) | **`483.2`** | `32` |
| `65,472` (`64K`) | Vanilla `SmolLM2` | `269.1` | `243,314.28` | `38.6` | `25.91 / 25.97` | `1,360.00` | `1,887.7` | `2,048` |
| `65,472` (`64K`) | `SmolPHOTON` `K=0` | **`14,900.3`** (**`55.37×`**) | **`4,395.25`** | **`689.1`** (**`17.85×`**) | `1.15 / 2.22` | **`23.94`** (**`56.8×`↓**) | **`484.6`** (**`3.90×`↓**) | `32` |
| `65,472` (`64K`) | `SmolPHOTON` `K=4` | **`14,873.5`** (**`55.27×`**) | **`4,403.20`** | **`571.1`** (**`14.80×`**) | `1.31 / 3.51` | **`27.19`** (**`50.0×`↓**) | **`494.8`** (**`3.81×`↓**) | `32` |

### 2.3 `1.7B` Scale: Vanilla `SmolLM2-1.7B` (Split-K) vs `SmolPHOTON-1.7B` v2

| Context (`max_seq`) | Engine / Arm | Prefill (`tok/s`) | TTFT (`ms`) | Decode (`tok/s`) | ITL `p50 / p95` (`ms`) | KV Alloc (`MiB`) | Live GPU `driver` (`MiB`) | Split-K Disp. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `64` (`8K`) | Vanilla `SmolLM2` | **`2,747.8`** | **`27.98`** | `206.7` | `4.85 / 4.99` | `816.00` | `2,836.5` | `0` |
| `64` (`8K`) | `SmolPHOTON` `K=0` | `1,677.3` | `39.64` | **`468.9`** (`2.27×`) | `1.58 / 4.39` | **`25.50`** (`32.0×`↓) | **`1,696.3`** | `0` |
| `64` (`8K`) | `SmolPHOTON` `K=4` | `1,645.1` | `40.42` | **`469.3`** (`2.27×`) | `1.58 / 4.27` | **`31.75`** (`25.7×`↓) | **`1,721.8`** | `0` |
| `2,048` (`8K`) | Vanilla `SmolLM2` | `3,496.7` | `591.72` | `170.9` | `5.85 / 5.90` | `816.00` | `2,836.5` | `1,536` |
| `2,048` (`8K`) | `SmolPHOTON` `K=0` | **`6,102.3`** (`1.75×`) | **`337.29`** | **`450.7`** (`2.64×`) | `1.62 / 4.90` | **`25.50`** (`32.0×`↓) | **`1,696.3`** | `0` |
| `2,048` (`8K`) | `SmolPHOTON` `K=4` | **`5,829.3`** (`1.67×`) | **`353.14`** | **`386.6`** (`2.26×`) | `1.76 / 5.15` | **`31.75`** (`25.7×`↓) | **`1,721.8`** | `0` |
| `7,936` (`8K`) | Vanilla `SmolLM2` | `1,124.0` | `7,070.49` | `104.6` | `9.55 / 9.64` | `816.00` | `2,836.5` | `1,536` |
| `7,936` (`8K`) | `SmolPHOTON` `K=0` | **`17,245.1`** (`15.34×`) | **`461.93`** | **`443.8`** (`4.24×`) | `1.62 / 5.26` | **`25.50`** (`32.0×`↓) | **`1,696.3`** | `0` |
| `7,936` (`8K`) | `SmolPHOTON` `K=4` | **`16,822.9`** (`14.97×`) | **`473.50`** | **`380.0`** (`3.63×`) | `1.75 / 5.67` | **`31.75`** (`25.7×`↓) | **`1,721.8`** | `0` |
| `16,320` (`16K`) | Vanilla `SmolLM2` | `557.8` | `29,270.72` | `68.7` | `14.55 / 14.60` | `1,632.00` | `3,652.5` | `1,536` |
| `16,320` (`16K`) | `SmolPHOTON` `K=0` | **`20,111.8`** (`36.06×`) | **`813.14`** | **`444.3`** (`6.47×`) | `1.65 / 5.10` | **`38.25`** (`42.7×`↓) | **`1,709.1`** | `24` |
| `16,320` (`16K`) | `SmolPHOTON` `K=4` | **`19,810.7`** (`35.52×`) | **`825.62`** | **`386.3`** (`5.62×`) | `1.75 / 5.32` | **`44.75`** (`36.5×`↓) | **`1,734.8`** | `24` |
| `32,704` (`32K`) | Vanilla `SmolLM2` | `280.9` | `116,464.19` | `42.0` | `23.81 / 23.88` | `3,264.00` | `5,284.5` | `1,536` |
| `32,704` (`32K`) | `SmolPHOTON` `K=0` | **`15,615.6`** (`55.59×`) | **`2,095.98`** | **`444.6`** (`10.59×`) | `1.62 / 5.14` | **`63.75`** (`51.2×`↓) | **`1,734.6`** | `24` |
| `32,704` (`32K`) | `SmolPHOTON` `K=4` | **`15,579.6`** (`55.46×`) | **`2,100.91`** | **`383.9`** (`9.14×`) | `1.76 / 5.37` | **`70.75`** (`46.1×`↓) | **`1,760.8`** | `24` |
| `65,472` (`64K`) | Vanilla `SmolLM2` | `158.9` | `412,103.76` | `23.0` | `43.48 / 43.63` | `6,528.00` (`6.38 GiB`) | `8,548.5` (`8.35 GiB`) | `1,536` |
| `65,472` (`64K`) | `SmolPHOTON` `K=0` | **`9,244.6`** (**`58.18×`**) | **`7,083.82`** | **`440.0`** (**`19.13×`**) | `1.63 / 5.47` | **`114.75`** (**`56.9×`↓**) | **`1,785.6`** (**`4.79×`↓**) | `24` |
| `65,472` (`64K`) | `SmolPHOTON` `K=4` | **`9,220.4`** (**`58.03×`**) | **`7,102.50`** | **`380.3`** (**`16.53×`**) | `1.77 / 5.72` | **`122.75`** (**`53.2×`↓**) | **`1,812.9`** (**`4.72×`↓**) | `24` |

**Key Scaling Observations:**
1. **Flat `O(1)` Decode Throughput up to `64K`:** Even with Split-K FlashDecoding active on both engines, Vanilla `SmolLM2-1.7B` decode slows `8.99×` from `64 → 64K` (`206.7 → 23.0 tok/s`) because every token streams `6.38 GiB` of INT8 KV across 24 layers. `SmolPHOTON-1.7B` v2 stays flat from `8K → 64K` (`443.8 → 440.0 tok/s` `K=0`; `380.0 → 380.3 tok/s` `K=4`) because `dec[1]` only attends to the `O(1)` `W=128` SWA ring (+ `K=4` recalled blocks) while `enc[2]` runs once every `16` tokens over `4,096` coarse latents using Split-K (`24` dispatches).
2. **`55×–60×` Faster `64K` Prefill & `50×–61×` Smaller KV:** `SmolPHOTON-1.7B` prefills `65,472` tokens in **`7.08 s`** (`1.74 GiB` steady-state GPU memory) vs **`412.1 s`** (`8.35 GiB` GPU memory) for Vanilla `SmolLM2-1.7B`. At `ctx = 64`, Vanilla remains `1.64×–3.38×` faster at prefill due to PHOTON's multi-stage encoder/decoder launch overhead on short prompts.

---

## 3. Long-Context Multi-Session Concurrency (`c = 1, 2, 4, 8` at `ctx = 8,192`, `gen = 64`)

Both engines run `c` independent sessions sharing one read-only `i8-nax16` weight set, executing on `c` independent Metal `CommandQueue`s (`prompt = 8,128`, `gen = 64`, `max_seq = 8,192`, `kv-i8`, Split-K active). `SmolPHOTON` releases lower-encoder KV across all `c` sessions and shared lower-encoder weights after prefill (`0` lower-encoder decode dispatches across every run; `live_buffers_after_teardown = 0`).

### 3.1 `1.7B` Multi-Session Concurrency (`ctx = 8,192`)

| Concurrency (`c`) | Arm | Aggregate Decode (`tok/s`) | Per-Request (`tok/s`) | ITL `p50 / p95` (`ms`) | Total KV Alloc (`MiB`) | Live GPU `driver` (`GiB`) | Split-K Disp. |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | Vanilla `SmolLM2` | `103.1` | `103.1` | `9.69 / 9.76` | `816.00` | `2.77` | `1,536` |
| `1` | `SmolPHOTON` `K=0` | **`434.1`** (`4.21×`) | **`434.1`** | `1.66 / 3.81` | **`25.50`** (`32.0×`↓) | **`1.66`** (`1.67×`↓) | `6` |
| `1` | `SmolPHOTON` `K=4` | **`383.3`** (`3.72×`) | **`383.3`** | `1.76 / 5.66` | **`31.75`** (`25.7×`↓) | **`1.68`** (`1.65×`↓) | `6` |
| `2` | Vanilla `SmolLM2` | `138.3` | `69.1` | `14.26 / 15.03` | `1,632.00` | `3.57` | `3,072` |
| `2` | `SmolPHOTON` `K=0` | **`612.4`** (`4.43×`) | **`306.2`** | `2.32 / 6.57` | **`51.00`** (`32.0×`↓) | **`1.68`** (`2.13×`↓) | `12` |
| `2` | `SmolPHOTON` `K=4` | **`525.1`** (`3.80×`) | **`262.6`** | `2.41 / 7.45` | **`63.50`** (`25.7×`↓) | **`1.73`** (`2.06×`↓) | `12` |
| `4` | Vanilla `SmolLM2` | `141.6` | `35.4` | `28.03 / 28.57` | `3,264.00` | `5.16` | `6,144` |
| `4` | `SmolPHOTON` `K=0` | **`655.2`** (`4.63×`) | **`163.8`** | `4.25 / 11.59` | **`102.00`** (`32.0×`↓) | **`1.74`** (`2.97×`↓) | `24` |
| `4` | `SmolPHOTON` `K=4` | **`545.0`** (`3.85×`) | **`136.2`** | `4.56 / 15.31` | **`127.00`** (`25.7×`↓) | **`1.84`** (`2.80×`↓) | `24` |
| `8` | Vanilla `SmolLM2` | `139.7` | `17.5` | `57.03 / 58.63` | `6,528.00` (`6.38 GiB`) | `8.35` | `12,288` |
| `8` | `SmolPHOTON` `K=0` | **`665.5`** (**`4.76×`**) | **`83.2`** | `8.34 / 22.61` | **`204.00`** (**`32.0×`↓**) | **`1.84`** (**`4.54×`↓**) | `48` |
| `8` | `SmolPHOTON` `K=4` | **`556.5`** (**`3.98×`**) | **`69.6`** | `8.73 / 30.08` | **`254.00`** (**`25.7×`↓**) | **`2.04`** (**`4.09×`↓**) | `48` |

### 3.2 `360M` Multi-Session Concurrency (`ctx = 8,192`)

| Concurrency (`c`) | Arm | Aggregate Decode (`tok/s`) | Per-Request (`tok/s`) | ITL `p50 / p95` (`ms`) | Total KV Alloc (`MiB`) | Live GPU `driver` (`GiB`)* | Split-K Disp. |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | Vanilla `SmolLM2` | `158.6` | `158.6` | `6.27 / 6.34` | `170.00` | `0.68` | `2,048` |
| `1` | `SmolPHOTON` `K=0` | **`680.0`** (`4.29×`) | **`680.0`** | `1.13 / 2.20` | **`5.34`** (`31.8×`↓) | `0.78`* | `8` |
| `1` | `SmolPHOTON` `K=4` | **`571.2`** (`3.60×`) | **`571.2`** | `1.29 / 3.87` | **`6.84`** (`24.8×`↓) | `0.67`* | `8` |
| `2` | Vanilla `SmolLM2` | `244.4` | `122.2` | `8.02 / 8.86` | `340.00` | `0.85` | `4,096` |
| `2` | `SmolPHOTON` `K=0` | **`1,143.8`** (`4.68×`) | **`571.9`** | `1.41 / 2.74` | **`10.69`** (`31.8×`↓) | `0.79`* | `16` |
| `2` | `SmolPHOTON` `K=4` | **`889.7`** (`3.64×`) | **`444.8`** | `1.60 / 3.90` | **`13.69`** (`24.8×`↓) | `0.69`* | `16` |
| `4` | Vanilla `SmolLM2` | `254.9` | `63.7` | `15.58 / 16.05` | `680.00` | `1.18` | `8,192` |
| `4` | `SmolPHOTON` `K=0` | **`1,137.2`** (`4.46×`) | **`284.3`** | `2.61 / 5.92` | **`21.38`** (`31.8×`↓) | `0.80`* | `32` |
| `4` | `SmolPHOTON` `K=4` | **`910.9`** (`3.57×`) | **`227.7`** | `3.00 / 8.43` | **`27.38`** (`24.8×`↓) | **`0.51`** (`2.31×`↓) | `32` |
| `8` | Vanilla `SmolLM2` | `259.4` | `32.4` | `30.69 / 31.44` | `1,360.00` | `1.85` | `16,384` |
| `8` | `SmolPHOTON` `K=0` | **`1,283.9`** (**`4.95×`**) | **`160.5`** | `4.85 / 12.04` | **`42.75`** (**`31.8×`↓**) | **`0.50`** (**`3.70×`↓**) | `64` |
| `8` | `SmolPHOTON` `K=4` | **`898.5`** (**`3.46×`**) | **`112.3`** | `5.85 / 18.91` | **`54.75`** (**`24.8×`↓**) | **`0.56`** (**`3.30×`↓**) | `64` |

*\*Note on `360M` `driver GiB` at `c=1..4`: macOS Metal's `[MTLDevice currentAllocatedSize]` retains recently freed private-heap pages from the immediately preceding `Vanilla 360M c=8` (`1.85 GiB`) run until the driver's pool reclaimer runs (observed between `c=4` and `c=8`, where `K=0` drops to `0.50 GiB` and `K=4` to `0.56 GiB`). Exact tracked KV allocation (`total_kv_allocated_bytes`) scales strictly linearly: `5.34 → 10.69 → 21.38 → 42.75 MiB` (`K=0`) and `6.84 → 13.69 → 27.38 → 54.75 MiB` (`K=4`).*

---

## 4. `>8K`, Split-K & Memory Bugs Found and Fixed

1. **`MetalSession.prefillCore` `~22 GiB` Transient Scratch Explosion & `INT32_MAX` Matrix Cliff at `64K` (`src/metal/photon_runtime.zig`):**
   - Unchunked `prefill_arena` at `65,472` tokens on `1.7B` with `K=4` previously sized `recall_mat_rows = 130,656` (`ffn_gate = 4.28 GiB > INT32_MAX`, overflowing `dextents<int32_t, 2>` in `matmul_i8_nax_f16_f32`), `SwaBatchedScratchLayout = 10.7 GiB`, and `prefill_recall_kv = 6.42 GiB`, plus `4,092` sequential `dec[2]` iterations in one command buffer.
   - **Fix:** (a) Chunked bottom-up encoder prefill (`ENC_PREFILL_CHUNK_ROWS = 2,048`) with intermediate CB flushes only when `num_full > 2,048` (preserving 1-CB prefill for `<= 8K`); (b) Exact N-layer receptive-tail SWA prefill (`tail_tok_start <= T - (N*W + 1)` aligned to `meta_size`, adding `start_chunk_idx` to `rope_chunked_prefix_f32` and `encodeSwaDecoderStackBatchedWithRecallAtOffset`), preserving 100% mathematical bit-equivalence for `swa_kv`, `dec_kv[0]`, `last_logits`, and logical `GenerationCounters`; (c) Compact unique-block chunked recall materialization (`RECALL_MAT_BATCH_BLOCKS = 64`) and tail-only Lightning Indexer scoring (`score_q_start..q_top`, cutting `prefill_scores_buf` from `67 MiB` to `1.08 MiB`). Verified exact CPU-vs-Metal parity (`<= 1e-4`) and `32K`/`64K` `O(T/16)` / `O(1)` scaling in `tests/longctx_test.zig`.
2. **Zig `0.17.1` `@min` Range-Narrowing Integer Overflow at `>32K` (`src/metal/photon_runtime.zig:4395`):**
   - `const recall_batch_blocks = @min(prefill_max_elig, RECALL_MAT_BATCH_BLOCKS);` (with comptime `64`) was narrowed to `u7` by Zig `0.17.1`, causing `recall_batch_blocks * 2` (`128`) to panic with `integer overflow` at `>= 32K` prompts. Fixed with explicit `: usize` annotations on `recall_batch_blocks`, `cur_rows`, and `b_cnt`.
3. **MSL `-Wsometimes-uninitialized` Threadgroup Scalars (`kernels/photon_ops.metal`):**
   - Replaced scalar `threadgroup float tg_g_max` / `tg_inv_g_sum` in `causal_sdpa_splitk_reduce_f32` with `threadgroup float tg_scalars[2]` for zero-warning compilation under both `-std=metal4.0` and `-std=metal4.1`.
4. **Vanilla `64K` Prefill GPU Watchdog & Core-Saturation Sizing (`benchmarks/vanilla_metal.zig`, `kernels/photon_ops.metal`):**
   - Added shared `simdgroup_float8x8` FlashAttention-2 INT8-KV prefill (`causal_sdpa_kv_i8_prefill_mma_f32`, `2.21×–2.63×` faster `8K` prefill, `2.86×` faster `32K` prefill) and bounded `VanillaMetalSession.prefill` chunks to `256` tokens at `>= 32K` (staying safely under macOS GPU CB timeout while saturating all `40` M5 Max cores).

---

# Part II: Tier 2 — Real `1K–8K` Long-Context Quality, NIAH Heatmaps, Multi-Needle & `T = 2,048` Continuation

**Raw JSON:** [m5_max_longctx_niah.json](results/m5_max_longctx_niah.json) (`135M`/`360M`/baselines) & [m5_max_17b_longctx_niah.json](results/m5_max_17b_longctx_niah.json) (`SmolPHOTON-1.7B` `T=2,048` continuation; `is_synthetic_fixture = false`, `live_buffers_at_teardown = 0`)  
**Reproduce:** `zig build bench -Doptimize=ReleaseFast -- --longctx-eval --json benchmarks/results/m5_max_longctx_niah.json` and `zig build bench -Doptimize=ReleaseFast -- --longctx-eval --scale 1.7b --photon-ckpt zig-out/models/smolphoton-1.7b.rfrt --json benchmarks/results/m5_max_17b_longctx_niah.json`

> **Eval Protocol & Anti-Leakage Guarantees:**
> - **Identical FP32 Evaluation:** Both Vanilla `SmolLM2-{135M,360M,1.7B}` (`VanillaMetalSession` FP32) and `SmolPHOTON` (`MetalSession` FP32 `RecGen` + `--release-lower-encoders`, **`0` lower-encoder decode dispatches**) run exact FP32 on the identical deterministic held-out WikiText-2 validation haystack (`zig-out/hf-cache/wikitext2-full`, `59,505` tokens, `niah_seed_base = 0x71E22A0000000001`, `multi_seed_base = 0x71E22B0000000001`).
> - **Strict Train / Eval Tag Disjointness:** Training copy synthesis uses `NEEDLE_TRAIN_TAGS` (`8` keys); held-out evaluation uses `NEEDLE_EVAL_TAGS` (`8` strictly disjoint keys + `1` distractor key per prompt), verified by unit test in `tests/longctx_test.zig`. Every needle sits strictly beyond the `W = 128` local SWA window (`dist >= 160` tokens, up to `7,351` tokens at `8K`), making `dec[1]`'s Lightning-Indexer sparse recall (`K = 4`) the sole exact path to the passcode.

---

## 5. `1K / 2K / 4K / 8K` Needle-in-a-Haystack (NIAH) Summary (`80` Trials / Model)

Each length aggregates `5` depths (`10%, 30%, 50%, 70%, 90%`) × `4` deterministic trials = `20` trials per length (`80` total). `hit %` is Lightning-Indexer routing hit rate (`K = 4` recalled blocks overlapping the needle's coarse block span).

### 5.1 Zero-Shot `T = 512` Baselines vs `T = 2,048` Continuation (`SmolPHOTON-*-longctx`) vs Vanilla `SmolLM2`

| Scale | Model / Arm (`FP32`, `0` lower disp.) | `1K` (`hit` / `ppl` / `tok` / **`full`**) | `2K` (`hit` / `ppl` / `tok` / **`full`**) | `4K` (`hit` / `ppl` / `tok` / **`full`**) | `8K` (`hit` / `ppl` / `tok` / **`full`**) |
|---|---|---|---|---|---|
| `135M` | Vanilla `SmolLM2-135M` | `—` / `3.49` / `83.0%` / `10.0%` | `—` / `4.37` / `81.8%` / `10.0%` | `—` / `4.50` / `78.8%` / `5.0%` | `—` / `6.43` / `76.7%` / `5.0%` |
| `135M` | `SmolPHOTON-135M` (`T=512`) `K=4` | `25%` / `66.72` / `16.0%` / `0.0%` | `10%` / `171.96` / `3.0%` / `0.0%` | `10%` / `129.21` / `9.6%` / `0.0%` | `0%` / `136.07` / `6.8%` / `0.0%` |
| `135M` | **`SmolPHOTON-135M-longctx` `K=4`** | **`90%`** / **`8.94`** / **`64.2%`** / **`30.0%`** | **`100%`** / **`1.96`** / **`85.9%`** / **`45.0%`** | **`85%`** / **`18.31`** / **`49.0%`** / **`25.0%`** | **`70%`** / `80.37` / `23.3%` / **`5.0%`** |
| `135M` | `SmolPHOTON-135M-longctx` `K=0` (abl.) | `0%` / `209.09` / `7.5%` / `0.0%` | `0%` / `340.53` / `8.1%` / `0.0%` | `0%` / `219.01` / `7.7%` / `0.0%` | `0%` / `263.99` / `6.8%` / `0.0%` |
| `360M` | Vanilla `SmolLM2-360M` | `—` / `2.80` / `85.8%` / `25.0%` | `—` / `3.16` / `83.8%` / `25.0%` | `—` / `2.93` / `86.5%` / `30.0%` | `—` / `3.56` / `84.5%` / `20.0%` |
| `360M` | `SmolPHOTON-360M` v2 (`T=512`) `K=4` | `85%` / `47.92` / `17.0%` / `0.0%` | `85%` / `65.81` / `13.1%` / `0.0%` | `45%` / `79.26` / `10.6%` / `0.0%` | `40%` / `94.30` / `6.8%` / `0.0%` |
| `360M` | **`SmolPHOTON-360M-longctx` `K=4`** | **`100%`** / **`5.93`** / **`64.2%`** / **`35.0%`** | **`100%`** / **`1.69`** / **`88.9%`** / **`65.0%`** | **`95%`** / **`7.65`** / **`60.6%`** / **`40.0%`** | **`80%`** / `31.77` / `36.9%` / **`15.0%`** |
| `360M` | `SmolPHOTON-360M-longctx` `K=0` (abl.) | `0%` / `159.19` / `3.8%` / `0.0%` | `0%` / `198.72` / `10.1%` / `0.0%` | `0%` / `144.71` / `6.7%` / `0.0%` | `0%` / `151.15` / `7.8%` / `0.0%` |
| `1.7B` | Vanilla `SmolLM2-1.7B` | `—` / `1.98` / `82.1%` / `5.0%` | `—` / `2.34` / `83.8%` / `20.0%` | `—` / `2.22` / `85.6%` / `25.0%` | `—` / `2.91` / `84.5%` / `20.0%` |
| `1.7B` | `SmolPHOTON-1.7B` (`T=512`, pre-longctx) `K=4` | `75%` / `33.84` / `23.6%` / `0.0%` | `55%` / `64.58` / `17.2%` / `0.0%` | `40%` / `82.90` / `12.5%` / `0.0%` | `15%` / `108.48` / `8.7%` / `0.0%` |
| `1.7B` | **`SmolPHOTON-1.7B` (`T=2,048`) `K=4`** | **`100%`** / **`4.10`** / **`71.7%`** / **`25.0%`** | **`100%`** / **`1.28`** / **`94.9%`** / **`75.0%`** | **`95%`** / **`5.37`** / **`66.3%`** / **`20.0%`** | **`90%`** / **`7.81`** / **`60.2%`** / **`15.0%`** |
| `1.7B` | `SmolPHOTON-1.7B` (`T=2,048`) `K=0` (abl.) | `0%` / `74.94` / `11.3%` / `0.0%` | `0%` / `109.14` / `5.1%` / `0.0%` | `0%` / `82.58` / `8.7%` / `0.0%` | `0%` / `80.14` / `8.7%` / `0.0%` |

### 5.2 `4 × 5` NIAH Depth Heatmaps (`full_exact %` / `tok_exact %` / `hit %`)

**`SmolPHOTON-1.7B` (`K = 4`, trained at `T = 2,048`, `27.42M` cum. tok):**

| Context | Depth `10%` | Depth `30%` | Depth `50%` | Depth `70%` | Depth `90%` |
|---:|---|---|---|---|---|
| **`1,024`** | **`50%`** (`82.6%`, `hit 100%`) | `0%` (`55.0%`, `hit 100%`) | `0%` (`73.9%`, `hit 100%`) | **`75%`** (`89.5%`, `hit 100%`) | `0%` (`57.1%`, `hit 100%`) |
| **`2,048`** | **`75%`** (`95.5%`, `hit 100%`) | **`50%`** (`89.5%`, `hit 100%`) | **`75%`** (`94.7%`, `hit 100%`) | **`75%`** (`95.2%`, `hit 100%`) | **`100%`** (`100.0%`, `hit 100%`) |
| **`4,096`** | `0%` (`52.4%`, `hit 100%`) | `0%` (`72.2%`, `hit 100%`) | `25%` (`63.2%`, `hit 100%`) | `0%` (`53.8%`, `hit 75%`) | **`75%`** (`95.0%`, `hit 100%`) |
| **`8,192`** | `0%` (`15.8%`, `hit 50%`) | `0%` (`47.8%`, `hit 100%`) | `25%` (`70.0%`, `hit 100%`) | `0%` (`78.9%`, `hit 100%`) | **`50%`** (`86.4%`, `hit 100%`) |

**Vanilla `SmolLM2-1.7B` (FP32 reference, full attention):**

| Context | Depth `10%` | Depth `30%` | Depth `50%` | Depth `70%` | Depth `90%` |
|---:|---|---|---|---|---|
| **`1,024`** | `25%` (`87.0%`) | `0%` (`80.0%`) | `0%` (`82.6%`) | `0%` (`78.9%`) | `0%` (`81.0%`) |
| **`2,048`** | `0%` (`81.8%`) | `50%` (`89.5%`) | `0%` (`78.9%`) | `25%` (`85.7%`) | `25%` (`83.3%`) |
| **`4,096`** | `25%` (`85.7%`) | `0%` (`77.8%`) | `0%` (`78.9%`) | `75%` (`96.2%`) | `25%` (`85.0%`) |
| **`8,192`** | `25%` (`84.2%`) | `25%` (`87.0%`) | `25%` (`85.0%`) | `0%` (`78.9%`) | `25%` (`86.4%`) |

**`SmolPHOTON-360M-longctx` (`K = 4`, trained at `T = 2,048`):**

| Context | Depth `10%` | Depth `30%` | Depth `50%` | Depth `70%` | Depth `90%` |
|---:|---|---|---|---|---|
| **`1,024`** | `25%` (`65.2%`, `hit 100%`) | `25%` (`50.0%`, `hit 100%`) | **`75%`** (`95.7%`, `hit 100%`) | `0%` (`42.1%`, `hit 100%`) | **`50%`** (`61.9%`, `hit 100%`) |
| **`2,048`** | **`50%`** (`81.8%`, `hit 100%`) | **`50%`** (`84.2%`, `hit 100%`) | **`75%`** (`94.7%`, `hit 100%`) | **`50%`** (`85.7%`, `hit 100%`) | **`100%`** (`100.0%`, `hit 100%`) |
| **`4,096`** | `0%` (`4.8%`, `hit 100%`) | `25%` (`55.6%`, `hit 75%`) | **`100%`** (`100.0%`, `hit 100%`) | `25%` (`57.7%`, `hit 100%`) | **`50%`** (`90.0%`, `hit 100%`) |
| **`8,192`** | `0%` (`10.5%`, `hit 75%`) | `0%` (`26.1%`, `hit 100%`) | `0%` (`30.0%`, `hit 100%`) | `25%` (`63.2%`, `hit 75%`) | **`50%`** (`54.5%`, `hit 50%`) |

**`SmolPHOTON-135M-longctx` (`K = 4`, trained at `T = 2,048`):**

| Context | Depth `10%` | Depth `30%` | Depth `50%` | Depth `70%` | Depth `90%` |
|---:|---|---|---|---|---|
| **`1,024`** | `25%` (`78.3%`, `hit 100%`) | `25%` (`60.0%`, `hit 100%`) | **`50%`** (`69.6%`, `hit 75%`) | `0%` (`47.4%`, `hit 100%`) | **`50%`** (`61.9%`, `hit 75%`) |
| **`2,048`** | `25%` (`77.3%`, `hit 100%`) | `25%` (`78.9%`, `hit 100%`) | **`75%`** (`94.7%`, `hit 100%`) | **`100%`** (`100.0%`, `hit 100%`) | `0%` (`77.8%`, `hit 100%`) |
| **`4,096`** | `0%` (`4.8%`, `hit 100%`) | `0%` (`27.8%`, `hit 75%`) | **`75%`** (`89.5%`, `hit 100%`) | `25%` (`61.5%`, `hit 75%`) | `25%` (`60.0%`, `hit 75%`) |
| **`8,192`** | `0%` (`10.5%`, `hit 50%`) | `0%` (`8.7%`, `hit 100%`) | `0%` (`5.0%`, `hit 75%`) | `25%` (`52.6%`, `hit 75%`) | `0%` (`40.9%`, `hit 50%`) |

**Vanilla `SmolLM2-360M` (FP32 reference, full attention):**

| Context | Depth `10%` | Depth `30%` | Depth `50%` | Depth `70%` | Depth `90%` |
|---:|---|---|---|---|---|
| **`1,024`** | `50%` (`91.3%`) | `25%` (`85.0%`) | `25%` (`87.0%`) | `0%` (`78.9%`) | `25%` (`85.7%`) |
| **`2,048`** | `25%` (`81.8%`) | `50%` (`89.5%`) | `0%` (`78.9%`) | `50%` (`90.5%`) | `0%` (`77.8%`) |
| **`4,096`** | `25%` (`85.7%`) | `0%` (`77.8%`) | `0%` (`78.9%`) | `75%` (`96.2%`) | `50%` (`90.0%`) |
| **`8,192`** | `0%` (`78.9%`) | `50%` (`91.3%`) | `25%` (`85.0%`) | `0%` (`78.9%`) | `25%` (`86.4%`) |

---

## 6. 2-Fact Multi-Needle Simultaneous Lookup (`2K` & `4K`, `16` Trials / Length)

Two independent held-out key-value passcodes are planted at `~20%` (Fact 1) and `~65%` (Fact 2) with `1` distractor at `~42%`; both facts are queried back-to-back at the end of the document (`0` lower-encoder decode dispatches across every PHOTON row).

| Scale | Model / Arm (`FP32`) | `2K` `f1 / f2 / both hit` | `2K` `ppl` / `tok` / **`both_full`** (`f1` / `f2`) | `4K` `f1 / f2 / both hit` | `4K` `ppl` / `tok` / **`both_full`** (`f1` / `f2`) |
|---|---|---|---|---|---|
| `135M` | Vanilla `SmolLM2-135M` | `—` | `3.08` / `80.2%` / `0.0%` (`0%` / `6.3%`) | `—` | `4.08` / `77.2%` / `0.0%` (`0%` / `6.3%`) |
| `135M` | `SmolPHOTON-135M` (`T=512`) `K=4` | `50%` / `0%` / `0%` | `181.39` / `4.3%` / `0.0%` | `12.5%` / `0%` / `0%` | `165.23` / `7.2%` / `0.0%` |
| `135M` | **`SmolPHOTON-135M-longctx` `K=4`** | **`100%` / `100%` / `100%`** | **`1.42`** / **`97.5%`** / **`75.0%`** (`93.8%` / `81.3%`) | `25.0%` / `81.3%` / `18.8%` | `46.39` / `40.1%` / `0.0%` (`0%` / `43.8%`) |
| `135M` | `SmolPHOTON-135M-longctx` `K=0` (abl.) | `0%` / `0%` / `0%` | `227.68` / `6.8%` / `0.0%` | `0%` / `0%` / `0%` | `220.65` / `6.6%` / `0.0%` |
| `360M` | Vanilla `SmolLM2-360M` | `—` | `2.41` / `82.7%` / `0.0%` (`18.8%` / `12.5%`) | `—` | `2.66` / `81.4%` / `0.0%` (`6.3%` / `12.5%`) |
| `360M` | `SmolPHOTON-360M` v2 (`T=512`) `K=4` | `93.8%` / `0%` / `0%` | `271.27` / `3.1%` / `0.0%` | `68.8%` / `0%` / `0%` | `219.59` / `6.0%` / `0.0%` |
| `360M` | **`SmolPHOTON-360M-longctx` `K=4`** | **`100%` / `100%` / `100%`** | **`1.47`** / **`96.3%`** / **`75.0%`** (`75.0%` / `93.8%`) | `37.5%` / `93.8%` / `31.3%` | `35.69` / `41.9%` / `0.0%` (`0%` / `50.0%`) |
| `360M` | `SmolPHOTON-360M-longctx` `K=0` (abl.) | `0%` / `0%` / `0%` | `186.58` / `4.9%` / `0.0%` | `0%` / `0%` / `0%` | `144.11` / `4.8%` / `0.0%` |
| `1.7B` | Vanilla `SmolLM2-1.7B` | `—` | `1.68` / `87.7%` / `18.8%` (`43.8%` / `31.3%`) | `—` | **`1.66`** / **`89.2%`** / **`18.8%`** (`43.8%` / `43.8%`) |
| `1.7B` | `SmolPHOTON-1.7B` (`T=512`, pre-longctx) `K=4` | `93.8%` / `0%` / `0%` | `85.97` / `12.3%` / `0.0%` | `75.0%` / `6.3%` / `6.3%` | `119.79` / `10.2%` / `0.0%` |
| `1.7B` | **`SmolPHOTON-1.7B` (`T=2,048`) `K=4`** | **`100%` / `100%` / `100%`** | **`1.22`** / **`96.9%`** / **`81.3%`** (`93.8%` / `87.5%`) | `62.5%` / `93.8%` / `56.3%` | `7.70` / `60.5%` / `0.0%` (`0%` / `87.5%`) |
| `1.7B` | `SmolPHOTON-1.7B` (`T=2,048`) `K=0` (abl.) | `0%` / `0%` / `0%` | `92.99` / `6.2%` / `0.0%` | `0%` / `0%` / `0%` | `71.21` / `8.4%` / `0.0%` |

---

## 7. Long-Document Perplexity (`T = 1,024`, `2,048`, `4,096`)

Exact FP32 token-only PPL evaluated over the identical `16,384`-token held-out WikiText-2 span (`16 × 1K`, `8 × 2K`, `4 × 4K` contiguous windows):

| Scale | Model / Arm (`FP32`) | `T = 1,024` (`16` win) | `T = 2,048` (`8` win) | `T = 4,096` (`4` win) | Monotonic? |
|---|---|---:|---:|---:|---|
| `135M` | Vanilla `SmolLM2-135M` | `12.671` | `11.503` | **`10.838`** | Yes (`-1.833`) |
| `135M` | `SmolPHOTON-135M` (`T=512`) `K=4` / `K=0` | `35.595` / `35.811` | `35.067` / `35.252` | `34.913` / `35.064` | Yes |
| `135M` | **`SmolPHOTON-135M-longctx` `K=4` / `K=0`** | **`32.953`** / `33.218` | **`32.452`** / `32.668` | **`32.228`** / `32.476` | **Yes (`-0.725`)** |
| `360M` | Vanilla `SmolLM2-360M` | `9.466` | `8.622` | **`8.145`** | Yes (`-1.321`) |
| `360M` | `SmolPHOTON-360M` v2 (`T=512`) `K=4` / `K=0` | `36.923` / `37.463` | `36.356` / `36.830` | `36.350` / `36.696` | Yes |
| `360M` | **`SmolPHOTON-360M-longctx` `K=4` / `K=0`** | **`31.535`** / `32.346` | **`30.939`** / `31.736` | **`31.051`** / `31.582` | `1K→2K` (`K=0` mono.) |
| `1.7B` | Vanilla `SmolLM2-1.7B` | `6.817` | `6.240` | **`5.897`** | Yes (`-0.920`) |
| `1.7B` | `SmolPHOTON-1.7B` (`T=512`, pre-longctx) `K=4` / `K=0` | `34.987` / `42.748` | `34.506` / `42.980` | `34.615` / `42.923` | `1K→2K` (`K=4` `-8.3` vs `K=0`) |
| `1.7B` | **`SmolPHOTON-1.7B` (`T=2,048`) `K=4` / `K=0`** | **`23.598`** / `29.276` | **`23.101`** / `29.339` | **`22.952`** / `29.374` | **Yes (`-0.646`, `K=4` `-6.42` vs `K=0`)** |

---

## 8. `T = 2,048` Answer-Weighted Continuation & Live CLI Recall Verification

### 8.1 Training Summary (`--needle-mix-ratio 0.25 --needle-answer-weight 25.0 --kl-mode full`, BF16-NAX on Apple M5 Max)

To break the `full_exact = 0%` ceiling without degrading language modeling, we extended `kernels/photon_train.metal`, `src/metal/train_kernels.zig`, `src/conversion/metal_distill.zig`, and `src/conversion/cli.zig` with:
- Per-token answer-span loss weighting (`--needle-answer-weight 25.0`) on both CE and full-vocab KL (strictly training-only; zero inference CLI or checkpoint schema changes).
- `T = 2,048` multi-depth copy synthesis (`70%` single-needle across `10%–90%` depths + `30%` 2-fact Multi-Needle at `~20%`/`~65%`, strictly using disjoint `NEEDLE_TRAIN_TAGS`) with dual-span Lightning Indexer CE + dense teacher block-attention KL + JEPA/EMA Smooth-L1 + scheduled `RecGen` (`p = 0.30`).

| Checkpoint (`zig-out/models/`, `is_synthetic_fixture=false`) | Continuation Run (`T=2,048` BF16-NAX) | `val_ppl_64` | `val_ppl_512` `K=4` / `K=0` (`no_coarse`) | `T=512` 64-Trial Needle `full` / `tok` / `ppl` | `192`-tok `RecGen` Drift (`5`-tok / `160`-tok) | CLI `parity` `K=4` (`216`-tok, `0` lower) | SHA-256 Prefix |
|---|---|---:|---|---|---|---|---|
| **`smolphoton-135m-longctx.rfrt`** (`165.6M` params) | `+25.38M` tok (`84.60M` cum.), `3,100` steps `B=4`, `9,702 tok/s`, `43.6 min`, `20.23 GB` | **`59.171`** (was `62.971`) | **`35.379`** / `35.685` (`52.495`, `+48.4%`) | **`32.81%`** (`21/64`, vs `7.81%` Van. `135M`) / `46.81%` / `33.74` | **`100.0%`** (`KL=0.0000`) / **`100.0%`** (`KL=0.0000`) | **PASS `3.24e-5`** (`16/16`) | `b311a69c...` |
| **`smolphoton-360m-longctx.rfrt`** (`428.4M` params) | `+11.26M` tok (`23.52M` cum.), `2,750` steps `B=2`, `4,751 tok/s`, `39.5 min`, `23.07 GB` | **`59.807`** (was `66.411`) | **`34.387`** (was `39.776`) / `35.022` (`43.200`, `+25.6%`) | **`20.31%`** (`13/64`, vs `18.75%` Van. `360M`) / `62.31%` / `6.40` | **`100.0%`** (`KL=0.0000`) / **`100.0%`** (`KL=0.0002`) | **PASS `4.58e-5`** (`16/16`) | `7f908df7...` |
| **`smolphoton-1.7b.rfrt`** (`1,871.3M` params) | `+20.47M` tok (`27.42M` cum.), `5,000` steps `B=2`, `1,720 tok/s`, `198.4 min`, `66.86 GiB` | **`46.409`** (all-time record; was `60.976`) | **`25.533`** (all-time record; was `37.466`) / `30.363` (`30.066`, `+17.75%`) | **`35.94%`** (`23/64`, vs `39.06%` Van. `1.7B`) / **`78.72%`** / **`3.01`** | **`100.0%`** (`KL=0.0000`) / `76.6%` (`cos_d=0.0000`, `div=147`) | **PASS `4.77e-5`** (`179`-tok, `16/16`) | `bded7164...` |

### 8.2 Live Standalone `./zig-out/bin/refract` `2K–7.5K` Verbatim Recall Demos (`i8-nax16` + `kv-i8`, `RecGen`, `--release-lower-encoders`)

| Model | Prompt Length & Needle | Arm | Live Greedy Output (`--temp 0`) | Prefill (`tok/s` / TTFT) | Decode (`tok/s`) | Live GPU `driver` | Lower Disp. |
|---|---:|---|---|---:|---:|---:|---:|
| **`SmolPHOTON-135M-longctx`** | `2,061` tok (`OrbitCode is H8R3N6.`, `~50%`) | **`K=4`** | **`H8R3N6`** (`H8R3N6N6N.`) | `19,574.7` (`105.3 ms`) | **`784.0`** | `229.5 MB` | `0` |
| **`SmolPHOTON-360M-longctx`** | `2,064` tok (`VaultKey is K7M4Q9.`, `~50%`) | **`K=4`** | **`K7M4Q9.`** (exact) | `9,177.0` (`224.9 ms`) | **`629.6`** | `497.5 MB` (`-137.3 MB`) | `0` |
| **`SmolPHOTON-360M-longctx`** | `4,087` tok (`EchoSeal is M9D5T2.`, `2×` extrap.) | **`K=4`** | **`M9D5T2.`** (exact) | **`17,752.5`** (`230.2 ms`) | **`546.2`** | `497.5 MB` (`-137.3 MB`) | `0` |
| **`SmolPHOTON-360M-longctx`** | `4,087` tok (`EchoSeal is M9D5T2.`, identical) | `K=0` (abl.) | `10000000000` (miss) | `18,415.7` (`221.9 ms`) | `652.1` | `489.0 MB` (`-137.3 MB`) | `0` |
| **`SmolPHOTON-1.7B`** | `2,529` tok (`VaultKey is K7M4Q9.`, `~50%`, default CLI) | **`K=4`** | **`K7M4Q9.`** (exact) | **`16,362.9`** (`154.6 ms`) | **`535.1`** | `1,805.6 MB` (`-557.6 MB`) | `0` |
| **`SmolPHOTON-1.7B`** | `2,529` tok (`VaultKey is K7M4Q9.`, identical) | `K=0` (abl.) | `VXKXX.` (miss) | `17,798.3` (`142.1 ms`) | `544.3` | `1,778.9 MB` (`-557.6 MB`) | `0` |
| **`SmolPHOTON-1.7B`** | `3,883` tok (`EchoSeal is M9D5T2.`, `~2×` extrap., default CLI) | **`K=4`** | **`M9D5T2.`** (exact) | **`20,785.4`** (`186.8 ms`) | **`540.9`** | `1,805.6 MB` (`-557.6 MB`) | `0` |
| **`SmolPHOTON-1.7B`** | `3,883` tok (`EchoSeal is M9D5T2.`, identical) | `K=0` (abl.) | `344XZG.` (miss) | `23,461.9` (`165.5 ms`) | `552.8` | `1,778.9 MB` (`-557.6 MB`) | `0` |
| **`SmolPHOTON-1.7B`** | `7,499` tok (`OrbitCode is H8R3N6.`, `~3.7×` extrap., default CLI) | **`K=4`** | **`H8R3N6.`** (exact) | **`28,723.0`** (`261.1 ms`) | **`534.2`** | `1,805.6 MB` (`-557.6 MB`) | `0` |
| **`SmolPHOTON-1.7B`** | `7,499` tok (`OrbitCode is H8R3N6.`, identical) | `K=0` (abl.) | `488888.` (miss) | `30,722.3` (`244.1 ms`) | `546.3` | `1,778.9 MB` (`-557.6 MB`) | `0` |

### 8.3 Tier 2 Inference & Training Bugs Found and Fixed

1. **Slow `1K–8K` FP32 Prefill SDPA (`kernels/photon_ops.metal`, `src/metal/photon_kernels.zig`):** Added tiled `simdgroup_float8x8` FlashAttention-2 FP32 prefill (`causal_sdpa_prefill_mma_f32`, automatically dispatched for `q_len >= 16, kv_len >= 128, head_dim <= 64`), speeding `8K` FP32 evaluation ~`10×` while keeping exact `<= 1e-5` parity.
2. **Zig `0.17.1` `@min` `u10` Narrowing Overflow in Chunked FP32 PPL (`benchmarks/vanilla_metal.zig`):** `const chunk_cap = @min(max_win, PREFILL_CHUNK_TOKENS)` narrowed `chunk_cap` to `u10`, causing `chunk_cap * @sizeOf(u32)` (`512 * 4 = 2048`) to wrap to `0` under `-Doptimize=ReleaseFast`. Fixed with explicit `: usize` annotations.
3. **Off-by-1 `answer_meta_start` on Block-Aligned Answers (`src/conversion/cli.zig`):** Fixed `answer_meta_start = (answer_start - 1) / meta_stride` so queries whose first answer token lands on a `16`-token block boundary supervise the preceding block's Lightning Indexer query rather than the next block.
4. **Full-Vocab KL Resume Sensitivity (`--kl-mode full` vs `topk64`):** Resuming a `full`-KL checkpoint with `--kl-mode topk64` caused an immediate `val_ppl_64` spike (`62.97 -> 103.10` in 10 steps) due to truncated-KL distribution shift; switching to `--kl-mode full` kept `kl` stable and drove `val_ppl_64` down monotonically (`62.97 -> 59.171` at `9,702 tok/s`).

### 8.4 Honest Scope & Remaining Limitations

- **Extrapolation Beyond `T = 2,048`:** At `2K` in-distribution, `SmolPHOTON-1.7B` hits **`75.0%` single-needle `full_exact`** (`94.9%` `tok`, `1.28` PPL, `100%` hit) and **`81.3%` 2-Fact Multi-Needle `both_full`** (`96.9%` `tok`, `1.22` PPL, `100%` `both_hit`), decisively beating Vanilla `SmolLM2-1.7B` (`20.0%` / `18.8%`). At `2×`–`4×` extrapolation (`4K`/`8K`), `1.7B` keeps `95%`/`90%` routing hit and slashes `8K` needle PPL `13.9×` (`108.48 -> 7.81`, `60.2%` `tok`, `15.0%` `full_exact`, `87.5%` Fact-2 exact at `4K`), though early `10%–30%` depths and `4K` Fact-1 (`~3,200` tok back, `both_full = 0.0%`) still drop off beyond the `T = 2,048` training horizon. Extending training sequence length to `T = 4,096–8,192` is the natural next step for flat `8K` generalization.
- **General Language-Modeling Gap:** While `T = 2,048` continuation cut `SmolPHOTON-1.7B` Long-Doc PPL by **`-33.7%`** (`34.62 -> 22.95`, strictly monotonic `23.60 -> 23.10 -> 22.95`) and set new all-time Refract records (`val_ppl_64 = 46.409`, `val_ppl_512 = 25.533`), 2T–11T-token Vanilla `SmolLM2` still leads by `3–4×` on general WikiText-2 Long-Doc PPL (`5.90–10.84` vs `22.95–32.23`) under our `23.5M–84.6M` single-M5-Max token budget.
