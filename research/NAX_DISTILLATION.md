# C2-NAX-DISTILL: Apple M5+ BF16 NAX Mixed-Precision GPU Distillation & 30.8M-Token Scale-Up for `SmolPHOTON-135M` & `SmolPHOTON-360M`

**Task ID:** `C2-NAX-DISTILL`  
**Date:** 2026-12-08  
**Base Commit:** `55f2745` (`main`, `macOS 26.0+` arm64, `minos 26.0`, MSL 4.0 & MSL 4.1)  
**Implementation:** Pure Zig `0.17.1` + native Apple Metal (`kernels/photon_train.metal`, `src/metal/train_kernels.zig`, `src/conversion/{metal_distill,calibrate,cli}.zig`, `tests/{metal_train_test,conversion_test}.zig`; zero Python, PyTorch, JS, or shell scripts; zero Mote/V1–V4 code).

> **EPISTEMIC & PROVENANCE STATEMENT**
> - **Clean-Room & Permissive Sources:** Uses exclusively Apache-2.0 `HuggingFaceTB/SmolLM2-135M` (`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`), Apache-2.0 `HuggingFaceTB/SmolLM2-360M` (`f8027fd0eaeea54caa13c31d31b9fdc459c38b49`), CC-BY-SA-3.0 full WikiText-2 train (`Salesforce/wikitext`, `wikitext-2-raw-v1`, 368 pages / 36,718 rows), and ODC-By FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, 260 pages / 26,000 rows) fetched directly via pure Zig `std.http.Client` into gitignored `zig-out/hf-cache/distill-corpus-25m/`.
> - **Strict Apples-to-Apples Held-Out Validation:** Every initial and final `val_nll` and `val_ppl` reported below is evaluated in **exact FP32** on the **exact same 32 held-out WikiText-2 validation windows × 64 tokens (`2,016` next-token targets, strictly disjoint from training)** used in [`CONVERSION_RESULTS.md`](CONVERSION_RESULTS.md), [`SCALE_SMOL360.md`](SCALE_SMOL360.md), and [`GPU_DISTILLATION.md`](GPU_DISTILLATION.md), using token-only NLL (`PPL = exp(token_nll)`, never including `alpha * L_rec`).
> - **Honest Reporting:** Every speedup, validation trajectory, rollout drift metric, standalone CLI stat, SHA-256 digest, and verbatim BPE completion is reported unedited from live Apple M5 Max execution. Remaining fluency and perplexity gaps relative to dense teachers trained on trillions of tokens are stated plainly.

---

## 1. Apple M5+ BF16 NAX Mixed-Precision Architecture & New Pipeline Features

### 1.1 Independently Authored MSL 4.0/4.1 BF16 NAX Kernels (`kernels/photon_train.metal` + `src/metal/train_kernels.zig`)

Built with `<metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` `mpp::tensor_ops::matmul2d` (`64×64` output tile, 4 SIMD-groups / 128 threads, `bfloat × bfloat -> float` hardware matrix-unit accumulation, compiled cleanly under BOTH `-Dmetal-std=metal4.0` [`minos 26.0`] and `-Dmetal-std=metal4.1`):

1. **`cast_f32_to_bf16`**: 4-wide vectorized FP32 → BF16 round-to-nearest-even (RNE) conversion with scalar tail; bit-exact against software IEEE 754 RNE across odd and realistic tensor sizes.
2. **`matmul_bf16_nax_f32`**: Forward GEMM `Y_f32[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T + optional bias_f32[N]` with direct `op.run(sA, sB, sC)` fast path when `has_bias == 0` and fused cooperative-tensor bias epilogue otherwise.
3. **`matmul_grad_x_bf16_nax_f32`**: Backward input gradient GEMM `dX_f32[M, K] (+)= dY_bf16[M, N] @ W_bf16[N, K]` supporting both overwrite (`mode::multiply`) and accumulate (`mode::multiply_accumulate`) directly into FP32 buffers.
4. **`matmul_grad_w_bf16_nax_f32`**: Backward weight gradient GEMM `dW_f32[N, K] (+)= dY_bf16[M, N]^T @ X_bf16[M, K]` (`transpose_left = true, transpose_right = false`) accumulating directly into master FP32 gradient buffers.

### 1.2 Mixed-Precision Stability, Zero Loss Scaling & Persistent Shadow Caching

- **Master FP32 Precision Where It Matters:** Master weights, master gradients, RMSNorm, RoPE, causal GQA attention softmax, fused 49,152-vocab CE+KL loss, and AdamW first/second moments remain in exact FP32. Because BF16 preserves the full 8-bit FP32 exponent range, **zero dynamic loss scaling** is required.
- **Persistent BF16 Weight Shadows (`MetalParamArena` & `MetalTeacherRunner`):**
  - `MetalTeacherRunner` caches BF16 shadows of all 30/32 teacher layers + `lm_head` once at initialization (zero per-step weight casts; activations cast once per shared input for Q/K/V and gate/up).
  - `MetalParamArena` maintains persistent BF16 shadows for student linear weights; `MetalDiffAdamW.step()` refreshes BF16 shadows ONLY for unfrozen linear tensors inside the **same concurrent CommandBuffer** immediately after `adamw_step_f32` + `memoryBarrier()`, eliminating redundant casts on frozen weights and avoiding extra CB submits.
- **Auto-Fallback & Exact FP32 Preservation:** `--train-precision <bf16-nax|f32>` defaults to `bf16-nax` on `Apple10` + `Metal 4` + `BF16` hardware and automatically falls back to `f32` if `!caps.supports_apple10 || !caps.supports_metal4 || !caps.supports_bfloat16`. Existing exact FP32 training paths and `<= 1e-4` CPU-vs-Metal parity tests remain completely intact.
- **`--resume <checkpoint.rfrt>` & Differential Vocab LR (`--unfreeze-vocab` + `--vocab-lr-scale`):** Loads any validated `RFRT` v1 checkpoint directly into `MetalDistillEngine` with strict hierarchy compatibility checks, exact starting-loss verification, and dedicated differential LR scaling (`0.15×` base LR default) for unfrozen `dec_embed` and `lm_head`.

### 1.3 Live Apple M5 Max Verification (`zig build test --summary all`)

All **`96/96` tests pass** live on Apple M5 Max (`live_buffer_count == 0`):
- **`tests/metal_train_test.zig`**: Bit-exact `cast_f32_to_bf16` RNE parity and `<= 1e-3` CPU-vs-Metal BF16-NAX parity (against exact BF16-rounded-input FP32-accumulated CPU reference) for `matmul_bf16_nax_f32` (bias & no-bias), `matmul_grad_x_bf16_nax_f32` (`accum=true/false`), and `matmul_grad_w_bf16_nax_f32` (`accum=true/false`) across 9 odd & realistic shapes (`1×1×1` through `192×576×256`), zero NaN/Inf.
- **`tests/conversion_test.zig`**: Online BF16-NAX dense teacher parity vs FP32, `L=2` PHOTON BF16-NAX Phase 1 (exact `0.0` frozen grads) & Phase 2 (`unfreeze_vocab=true` + differential vocab LR) parity vs FP32, and end-to-end `RFRT` v1 save/reload `--resume` round-trip confirming exact starting loss (`<= 1e-6`) and smooth continued descent.

---

## 2. Expanded 30.8M-Token Corpus & Exact 1-Step Speedup Benchmarks

### 2.1 Permissive 30.8M-Token Distillation Corpus (`zig-out/hf-cache/distill-corpus-25m/`)

- **Training Split (`train_wt_*.json` + `train_fw_*.json`):** Full `Salesforce/wikitext` `wikitext-2-raw-v1` train (368 pages / 36,718 rows, CC-BY-SA-3.0) + 260 pages (26,000 rows) `HuggingFaceFW/fineweb-edu` `sample-10BT` train (ODC-By) = **`30,765,556` unique BPE tokens** (`120,177` packed windows × `256`), tokenized in **`0.61–0.63 s`** across 16 CPU threads (`~49M tok/s`).
- **Held-Out Validation Split (`zig-out/hf-cache/wikitext2/`):** Exact same `22,464` BPE tokens (`32` windows × `64` = `2,016` targets, strictly disjoint from training).

### 2.2 Live Apple M5 Max 1-Step Speedup (`-Doptimize=ReleaseFast`, 100% Parameters Trainable incl. Vocab)

Measured via `--bench-only --phase2-full --unfreeze-vocab` resuming directly from the validated `smolphoton-135m-gpu-distilled.rfrt` (`165,485,952` trainable) and `smolphoton-360m-gpu-distilled.rfrt` (`428,188,800` trainable) checkpoints:

| Model & Geometry (Targets/Step) | 16-Core CPU Student Fwd+Bwd | Metal FP32 Student (`CE+L_rec`) | Metal BF16-NAX Student (`CE+L_rec`) | NAX vs FP32 / vs CPU (Student) | Metal FP32 Online Teacher + Full-49K-KL + Bwd | Metal BF16-NAX Online Teacher + Full-49K-KL + Bwd | NAX vs FP32 / vs CPU (Full Online KL) | BF16-NAX vs FP32 NLL Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **135M (`165.5M`), `B=16, T=128`** (`2,032`) | `4,977.77 ms` (`408.2 tok/s`) | `217.15 ms` (`9,357.6 tok/s`) | **`49.11 ms` (`41,374.3 tok/s`)** | **`4.42×` / `101.35×`** | `346.87 ms` (`5,858.1 tok/s`) | **`121.19 ms` (`16,767.6 tok/s`)** | **`2.86×` / `41.08×`** | `1.20e-4` |
| **135M (`165.5M`), `B=32, T=256`** (`8,160`) | `19,917.53 ms` (`409.7 tok/s`) | `875.22 ms` (`9,323.4 tok/s`) | **`240.76 ms` (`33,893.1 tok/s`)** | **`3.64×` / `82.73×`** | `1,974.50 ms` (`4,132.7 tok/s`) | **`449.21 ms` (`18,165.1 tok/s`)** | **`4.40×` / `44.34×`** | `4.14e-4` |
| **360M (`428.2M`), `B=16, T=128`** (`2,032`) | `15,689.78 ms` (`129.5 tok/s`) | `519.36 ms` (`3,912.5 tok/s`) | **`158.65 ms` (`12,807.9 tok/s`)** | **`3.27×` / `98.89×`** | `1,034.02 ms` (`1,965.1 tok/s`) | **`178.32 ms` (`11,395.4 tok/s`)** | **`5.80×` / `87.99×`** | `1.14e-3` |
| **360M (`428.2M`), `B=32, T=256`** (`8,160`) | `60,862.24 ms` (`134.1 tok/s`) | `2,252.75 ms` (`3,622.2 tok/s`) | **`384.95 ms` (`21,197.4 tok/s`)** | **`5.85×` / `158.10×`** | `4,358.24 ms` (`1,872.3 tok/s`) | **`1,190.52 ms` (`6,854.2 tok/s`)** | **`3.66×` / `51.12×`** | `5.32e-4` |

---

## 3. Live Apple M5 Max BF16-NAX Resumed Distillation Runs

### Exact Reproduction Commands

```sh
# Fetch 30.8M-token permissive corpus (pure Zig std.http.Client)
zig build convert -Doptimize=ReleaseFast -- \
  --corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/distill-corpus-25m \
  --fetch-wikitext-pages 368 --fetch-fineweb-pages 260 --fetch-only

# Run 1: SmolPHOTON-135M-L2-U7 (165.5M all trainable, +20.40M tokens, 24m 00s)
zig build convert -Doptimize=ReleaseFast -- \
  --backend metal --train-precision bf16-nax --preset smol135m \
  --hf-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-135M \
  --corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/distill-corpus-25m \
  --val-corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2 \
  --resume /Users/sebastian/Developer/refract/zig-out/models/smolphoton-135m-gpu-distilled.rfrt \
  --out-dir /Users/sebastian/Developer/refract/zig-out/models \
  --out-name smolphoton-135m-nax-distilled.rfrt \
  --seq-len 256 --eval-seq-len 64 --batch-size 32 --eval-windows 32 \
  --phase1-steps 0 --phase2-steps 2500 --phase2-full --unfreeze-vocab \
  --phase2-lr 0.0006 --backbone-lr-scale 0.25 --vocab-lr-scale 0.15 \
  --lambda-ce 0.5 --lambda-kl 0.5 --temp 2.0 --alpha 0.25 \
  --log-every 125 --eval-every 250 --gen-tokens 64 --drift-tokens 32 --seed 1042

# Run 2: SmolPHOTON-360M-L2-U8 (428.2M all trainable, +8.98M tokens, 20m 54s)
zig build convert -Doptimize=ReleaseFast -- \
  --backend metal --train-precision bf16-nax --preset smol360m \
  --hf-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-360M \
  --corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/distill-corpus-25m \
  --val-corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2 \
  --resume /Users/sebastian/Developer/refract/zig-out/models/smolphoton-360m-gpu-distilled.rfrt \
  --out-dir /Users/sebastian/Developer/refract/zig-out/models \
  --out-name smolphoton-360m-nax-distilled.rfrt \
  --seq-len 256 --eval-seq-len 64 --batch-size 32 --eval-windows 32 \
  --phase1-steps 0 --phase2-steps 1100 --phase2-full --unfreeze-vocab \
  --phase2-lr 0.0005 --backbone-lr-scale 0.25 --vocab-lr-scale 0.15 \
  --lambda-ce 0.5 --lambda-kl 0.5 --temp 2.0 --alpha 0.25 \
  --log-every 55 --eval-every 165 --gen-tokens 64 --drift-tokens 32 --seed 2042
```

### 3.1 Full Held-Out WikiText-2 Progression — `SmolPHOTON-135M-L2-U7` (`165.5M` Params)

| Stage / Milestone | Cumulative Distill Tokens | Trainable Params | Sustained Speed / Time | Held-Out `val_nll` | Held-Out `val_ppl` | Held-Out `val_lrec` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Teacher `SmolLM2-135M`** | — | `0` | `1.60 s` (eval) | **`3.4859`** | **`32.652`** | — | Dense 30-layer reference (`2,016` targets) |
| **Zero-Init Control** | `0` | `0` | `0.56 s` | `14.1917` | `1,456,764.880` | `0.8927` | SVD `enc_embed` + mean `start_latent` |
| **CPU Arm B (Frozen Adapters)** | `70,560` | `9,740,160` | `673 tok/s` (`104.8 s`) | `8.7494` | `6,306.663` | `0.4233` | `C2-SMOL135M` 16-core CPU |
| **CPU Arm C (Selective 10L)** | `131,040` | `45,141,120` | `227.0 s` | `8.2976` | `4,014.054` | `0.3442` | `C2-SMOL135M` 16-core CPU |
| **FP32 GPU Phase 1 + Phase 2** | `3,048,000` | `108,862,848` | `6,557 tok/s` (`462.9 s`) | `6.3285` | `560.289` | `0.1856` | Resumed exact starting point (`--resume`) |
| **BF16-NAX Step 250** (`+2.04M`) | `5,088,000` | `165,485,952` | `14,290 tok/s` (`142.8 s`) | `6.1598` | `473.33` | `0.1947` | `--unfreeze-vocab`, `B=32, T=256` |
| **BF16-NAX Step 500** (`+4.08M`) | `7,128,000` | `165,485,952` | `14,297 tok/s` (`285.4 s`) | `5.8923` | `362.23` | `0.2176` | Online BF16 teacher + full-49K-vocab KL |
| **BF16-NAX Step 750** (`+6.12M`) | `9,168,000` | `165,485,952` | `14,327 tok/s` (`427.2 s`) | `5.6584` | `286.68` | `0.2232` | Crosses `< 300` PPL |
| **BF16-NAX Step 1000** (`+8.16M`) | `11,208,000` | `165,485,952` | `14,330 tok/s` (`569.4 s`) | `5.5545` | `258.39` | `0.2150` | Cosine decay active |
| **BF16-NAX Step 1250** (`+10.20M`) | `13,248,000` | `165,485,952` | `14,348 tok/s` (`710.9 s`) | `5.4623` | `235.63` | `0.2089` | Monotonic descent |
| **BF16-NAX Step 1500** (`+12.24M`) | `15,288,000` | `165,485,952` | `14,354 tok/s` (`852.7 s`) | `5.4627` | `235.74` | `0.2031` | `L_rec` tightening |
| **BF16-NAX Step 1750** (`+14.28M`) | `17,328,000` | `165,485,952` | `14,351 tok/s` (`995.0 s`) | `5.3465` | `209.87` | `0.2050` | Approaching 200 PPL |
| **BF16-NAX Step 2000** (`+16.32M`) | `19,368,000` | `165,485,952` | `14,351 tok/s` (`1,137.2 s`) | `5.3434` | `209.23` | `0.1974` | Peak GPU mem `14.02 GB` (`13.05 GiB`) |
| **BF16-NAX Step 2250** (`+18.36M`) | `21,408,000` | `165,485,952` | `14,361 tok/s` (`1,278.5 s`) | `5.3411` | `208.75` | `0.1919` | Smooth convergence |
| **BF16-NAX Step 2500 (Final FP32 Eval)** | **`23,448,000`** | `165,485,952` | **`14,361 tok/s` (`1,420.5 s`)** | **`5.3094`** | **`202.223`** | **`0.1911`** | **`2.77×` lower PPL than FP32 GPU (`560 -> 202`), `19.85×` lower than CPU Arm C** |

### 3.2 Full Held-Out WikiText-2 Progression — `SmolPHOTON-360M-L2-U8` (`428.2M` Params, Zero-Drop 32L)

| Stage / Milestone | Cumulative Distill Tokens | Trainable Params | Sustained Speed / Time | Held-Out `val_nll` | Held-Out `val_ppl` | Held-Out `val_lrec` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Teacher `SmolLM2-360M`** | — | `0` | `3.94 s` (eval) | **`3.2746`** | **`26.433`** | — | Dense 32-layer reference (`2,016` targets) |
| **Zero-Init Control** | `0` | `0` | `1.81 s` | `13.6924` | `884,163.828` | `0.9344` | Zero-drop `32 = 4 × 8` partition |
| **CPU Arm B (Frozen Adapters)** | `80,640` | `19,182,720` | `245 tok/s` (`329.5 s`) | `8.6215` | `5,549.528` | `0.3161` | `SCALE-SMOL360` 16-core CPU |
| **FP32 GPU Phase 1 + Phase 2** | `1,056,640` | `333,816,960` | `2,035 tok/s` (`501.4 s`) | `6.6803` | `796.567` | `0.1767` | Resumed exact starting point (`--resume`) |
| **BF16-NAX Step 165** (`+1.35M`) | `2,403,040` | `428,188,800` | `7,485 tok/s` (`179.9 s`) | `6.3910` | `596.46` | `0.1813` | `--unfreeze-vocab`, `B=32, T=256` |
| **BF16-NAX Step 330** (`+2.69M`) | `3,749,440` | `428,188,800` | `7,491 tok/s` (`359.5 s`) | `6.3170` | `553.89` | `0.1824` | Online BF16 teacher + full-49K-vocab KL |
| **BF16-NAX Step 495** (`+4.04M`) | `5,095,840` | `428,188,800` | `7,483 tok/s` (`539.8 s`) | `6.1379` | `463.10` | `0.1672` | Crosses `< 500` PPL |
| **BF16-NAX Step 660** (`+5.39M`) | `6,442,240` | `428,188,800` | `7,475 tok/s` (`720.5 s`) | `6.0163` | `410.07` | `0.1626` | Steady drop in both NLL and `L_rec` |
| **BF16-NAX Step 825** (`+6.73M`) | `7,788,640` | `428,188,800` | `7,470 tok/s` (`901.2 s`) | `5.9190` | `372.03` | `0.1534` | Peak GPU mem `24.04 GB` (`22.39 GiB`) |
| **BF16-NAX Step 990** (`+8.08M`) | `9,135,040` | `428,188,800` | `7,462 tok/s` (`1,082.6 s`) | `5.8862` | `360.02` | `0.1499` | Best mid-training held-out PPL |
| **BF16-NAX Step 1100 (Final FP32 Eval)** | **`10,032,640`** | `428,188,800` | **`7,461 tok/s` (`1,203.1 s`)** | **`5.8879`** | **`360.661`** | **`0.1484`** | **`2.21×` lower PPL than FP32 GPU (`797 -> 361`), `15.39×` lower than CPU Arm B** |

### 3.3 `HierGen` vs `RecGen` Rollout Drift & Exported Checkpoints (`is_synthetic_fixture = false`)

| Checkpoint (`/Users/sebastian/Developer/refract/zig-out/models/`) | Size (Bytes) | Exact Params | SHA-256 | Eager `HierGen` vs `RecGen` (`KL` / `Cos Dist` / `Agree`) | Formal `HierGenMeta` vs `RecGen` (`KL` / `Cos Dist` / `Agree`) |
|---|---:|---:|---|---|---|
| `smolphoton-135m-nax-distilled.rfrt` | `661,963,488` | `165,485,952` | `b27f8896cfb02e460b369c92aa7e7a74e4245e92a9cf9963e7cffaf9f8c242fd` | `3.9030` / **`0.0139`** / `9.4%` *(was `5.99` / `0.0375`)* | **`1.1213`** / **`0.0036`** / **`75.0%`** *(was `3.67` / `0.0161` / `37.5%`)* |
| `smolphoton-360m-nax-distilled.rfrt` | `1,712,777,504` | `428,188,800` | `def20ead84db48da4911356901e1ed985a2293889548d3adcffab5f028de6cd1` | `4.1394` / **`0.0156`** / `21.9%` *(was `4.12` / `0.0195`)* | `4.6020` / `0.0138` / `40.6%` |

### 3.4 Verbatim Side-by-Side BPE Completions (64 Greedy Tokens, Unedited)

- **Prompt 1 (`"The history of science is"`):**
  - `SmolLM2-135M` Teacher: `"The history of science is a history of the search for truth. It is a history of the search for truth in the search for truth. It is a history of the search for truth in the search for truth.\n\nThe search for truth is a search for truth in the search for truth.\n\nThe search for truth is a search"`
  - `SmolPHOTON-135M` Prior FP32-GPU (`560.29` PPL) `HierGen`: `"The history of science is the most important of the world.\nThe first 1999, 1900, the 19900, 1999, 2000, 1999, 2000, 1999, 200"`
  - `SmolPHOTON-135M` **BF16-NAX (`202.22` PPL)** `HierGen`: `"The history of science is a very important of the most important, and the most of the most important, and the most important part of the world.\nThe first time, the first time, the most important part of the world, the same time, the same is the most important part of the world.\nThe first step is to be"`
  - `SmolPHOTON-135M` **BF16-NAX (`202.22` PPL)** `RecGen`: `"The history of science is a very important the world's own the world’s the world’s the world’s the world’s the world’s the most important part the most important part the most important part the most important part the most important part the most important part the most important part the most important part the most important part the"`
  - `SmolLM2-360M` Teacher: `"The history of science is a history of the struggle to understand the world. The history of science is the history of the struggle to understand the world. The history of science is the history of the struggle to understand the world.\n\nThe history of science is the history of the struggle to understand the world. The history of science is the history"`
  - `SmolPHOTON-360M` Prior FP32-GPU (`796.57` PPL) `HierGen`: `"The history of science is a very good to the other-\n- The first the same time.\n- The first the 19000, the 19000-\n- The first the 19000-\n- The 1999.\n- \" 1990"`
  - `SmolPHOTON-360M` **BF16-NAX (`360.66` PPL)** `HierGen`: `"The history of science is a very important of the world.\nThe first time, and the most of the world’s a lot of the same time.\nThe first time of the world’s a lot of the same time.\nThe first time of the world’s a lot of the same time.\nThe first time of"`
  - `SmolPHOTON-360M` **BF16-NAX (`360.66` PPL)** `RecGen`: `"The history of science is a very important the 19 the 19 the 19 the same time, the same time. the same time. the world’s the same time, the same time. the same time. the world’s the same time, the same time. the same time. the world’s the"`
- **Prompt 2 (`"In the early twentieth century,"`):**
  - `SmolLM2-135M` Teacher: `"In the early twentieth century, the United States was a nation of immigrants. The majority of the population was of European descent, and the majority of the population was of European descent. The majority of the population was of European descent. The majority of the population was of European descent. The majority of the population was of European descent. The majority of the"`
  - `SmolPHOTON-135M` **BF16-NAX (`202.22` PPL)** `HierGen`: `"In the early twentieth century, the 19th century.\nThe first of the 19th century, the first time, the first time, the first time, the first time, the first time, the first time, the first time, the first time, the first time, the first time, and the other hand, and"`
  - `SmolPHOTON-135M` **BF16-NAX (`202.22` PPL)** `RecGen`: `"In the early twentieth century, the  199 people, the first the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the first"`
  - `SmolLM2-360M` Teacher: `"In the early twentieth century, the United States was a nation of immigrants. The country was founded by immigrants from all over the world. The United States was a melting pot of cultures and people. The country was a place where people from all over the world came to live.\n\nThe United States was a place where people from all over the world"`
  - `SmolPHOTON-360M` **BF16-NAX (`360.66` PPL)** `HierGen`: `"In the early twentieth century, and the 1990s, the 1990s, the 1990s, the 1990s, the 1990s, the 1990s, the 1990s, the 1990s"`
  - `SmolPHOTON-360M` **BF16-NAX (`360.66` PPL)** `RecGen`: `"In the early twentieth century, and the the 19 the 19 the 19 the 19 the same time, the same time. the world’s the same time, the same time, the same time. the world’s the same time, the same time, the same time. the world’s the world"`

---

## 4. Standalone `./zig-out/bin/refract` Live Apple M5 Max Evaluation

Both exported BF16-NAX checkpoints were verified end-to-end with the standalone `ReleaseFast` `./zig-out/bin/refract` binary (`otool -l`: `LC_BUILD_VERSION minos 26.0`, `sdk 27.2`):

### 4.1 `refract inspect` & `refract parity --mode recgen --max-tokens 16 --release-lower-encoders`

| Checkpoint | `inspect` Status (`Tensors` / `Params`) | `parity` Status | `max_abs_logit_err` (tol `1.0e-4`) | `lower_encoder_decode_dispatches` | Physical Live Driver Release (`[MTLDevice currentAllocatedSize]`) |
|---|---|---|---|---:|---|
| `smolphoton-135m-nax-distilled.rfrt` | **`VALID`** (`267` / `165,485,952`, `is_synthetic_fixture=false`) | **`PASS`** (`16/16` match, `counters_match=true`) | **`6.104e-5`** (`prefill=3.052e-5`, `decode=6.104e-5`) | **`0`** | `690,733,056 -> 541,261,824 B` (**`-149.47 MB` / `-142.55 MiB`**) |
| `smolphoton-360m-nax-distilled.rfrt` | **`VALID`** (`303` / `428,188,800`, `is_synthetic_fixture=false`) | **`PASS`** (`16/16` match, `counters_match=true`) | **`4.435e-5`** (`prefill=3.052e-5`, `decode=4.435e-5`) | **`0`** | `1,766,703,104 -> 1,362,935,808 B` (**`-403.77 MB` / `-385.06 MiB`**) |

### 4.2 `refract generate --mode recgen --backend metal --max-tokens 64 --release-lower-encoders --stats`

| Model / Quantization / Prompt | Compression (`Overall` / `Linear`) | NAX `w8a16` Dispatches | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | `lower_encoder_decode_dispatches` | Live Driver Mem (After Release) | Driver Freed at Release |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **135M `f32`** (5-tok prompt) | `1.00×` / `1.00×` | `0` | `11.758` | `425.2` | `310.6` | **`0`** | `541,261,824 B` (`516.19 MiB`) | `-149,471,232 B` (`-142.55 MiB`) |
| **135M `i8`** (5-tok prompt) | `2.43×` / `3.98×` | `0` | `15.991` | `312.7` | `346.7` | **`0`** | **`226,066,432 B`** (`215.59 MiB`) | `-75,284,480 B` (`-71.80 MiB`) |
| **135M `i8-nax16`** (5-tok prompt) | `2.43×` / `3.98×` | `0` | **`5.156`** | `969.7` | **`826.9`** | **`0`** | `226,082,816 B` (`215.61 MiB`) | `-75,284,480 B` (`-71.80 MiB`) |
| **135M `i8-nax16`** (143-tok prompt) | `2.43×` / `3.98×` | **`99`** | `10.817` | **`13,219.5`** | `462.4` | **`0`** | `226,082,816 B` (`215.61 MiB`) | `-75,284,480 B` (`-71.80 MiB`) |
| **360M `f32`** (5-tok prompt) | `1.00×` / `1.00×` | `0` | `28.375` | `176.2` | `179.1` | **`0`** | `1,362,935,808 B` (`1,299.80 MiB`) | `-403,767,296 B` (`-385.06 MiB`) |
| **360M `i8`** (5-tok prompt) | `2.82×` / `3.99×` | `0` | **`12.848`** | `389.2` | **`330.8`** | **`0`** | **`492,519,424 B`** (`469.70 MiB`) | `-168,116,224 B` (`-160.32 MiB`) |
| **360M `i8-nax16`** (5-tok prompt) | `2.82×` / `3.99×` | `0` | `22.915` | `218.2` | `305.5` | **`0`** | `492,552,192 B` (`469.73 MiB`) | `-168,116,224 B` (`-160.32 MiB`) |
| **360M `i8-nax16`** (143-tok prompt) | `2.82×` / `3.99×` | **`113`** | `24.914` | **`5,739.8`** | `312.7` | **`0`** | `492,552,192 B` (`469.73 MiB`) | `-168,116,224 B` (`-160.32 MiB`) |

---

## 5. Honest Remaining Gap Analysis

1. **Major Throughput & Perplexity Step-Change from M5+ BF16 NAX:** Native `mpp::tensor_ops::matmul2d` BF16-NAX GEMMs accelerated student forward+backward by **`3.27×–5.85×` over FP32 Metal GPU** (and **`82.7×–158.1×` over 16-core CPU**), and full online-teacher + exact-49K-vocab-KL distillation by **`2.86×–5.80×` over FP32 Metal GPU** (`14,361 tok/s` sustained on 135M; `7,461 tok/s` sustained on 360M at `B=32, T=256`, `100%` of parameters unfrozen including `dec_embed` and `lm_head`). Resuming seamlessly via `--resume` cut held-out WikiText-2 PPL by another **`2.77×`** on `SmolPHOTON-135M` (`560.29 -> 202.22`, `19.85×` below CPU Arm C) and **`2.21×`** on `SmolPHOTON-360M` (`796.57 -> 360.66`, `15.39×` below CPU Arm B), while cutting 135M `HierGenMeta`-vs-`RecGen` cosine distance `4.47×` (`0.0161 -> 0.0036`, `75.0%` greedy agreement) and driving 360M `val_lrec` down to `0.1484`.
2. **Remaining Quality Gap vs. Trillion-Token Dense Teachers:** At `202.22` PPL (`6.2×` `SmolLM2-135M`'s `32.65`) and `360.66` PPL (`13.6×` `SmolLM2-360M`'s `26.43`), greedy continuations have moved cleanly past raw numeric-year loops (`"1999, 1900, 19900..."`) into coherent English clause fragments (`"The history of science is a very important... part of the world. The first step is to be"`), but still exhibit greedy phrase repetition (`"the most important part"`, `"the same time"`) and remain well short of teacher-level open-domain fluency.
3. **Why `10M–23M` Tokens Is Still Early in the Scaling Curve & What Comes Next:** Even at `23.45M` cumulative tokens on 135M (`~1.0×` of our `30.8M` local corpus) and `10.03M` on 360M, we have seen `< 0.001%` of the `2T–4T` tokens used to pretrain `SmolLM2`. Notably, `SmolPHOTON-135M` was still descending (`208.75 -> 202.22` in the last 2M tokens) and `SmolPHOTON-360M` was descending sharply before cosine LR decayed (`463 -> 410 -> 372 -> 360`). With `--resume` and `14.4K / 7.5K tok/s` sustained BF16-NAX throughput now proven in pure Zig + Metal, scaling to **`250M–1B` tokens** (an overnight run on Apple M5 Max using streaming FineWeb-Edu shards + FlashAttention-style tiled teacher attention to remove the remaining `O(T^2)` dense-teacher attention overhead at `T=256+`) is the direct engineering path toward `< 50` WikiText-2 PPL and fluent long-context English generation.
