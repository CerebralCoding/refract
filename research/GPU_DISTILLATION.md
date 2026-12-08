# C2-GPU-DISTILL: Metal GPU-Accelerated Multi-Million-Token Distillation for `SmolPHOTON-135M` & `SmolPHOTON-360M`

**Task ID:** `C2-GPU-DISTILL`  
**Date:** 2026-12-08  
**Base Commit:** `47257c4` (`main`, `macOS 26.0+` arm64, `minos 26.0`, MSL 4.0 & MSL 4.1)  
**Implementation:** Pure Zig `0.17.1` + native Apple Metal (`kernels/photon_train.metal`, `src/metal/train_kernels.zig`, `src/conversion/{metal_distill,calibrate,cli,mod}.zig`, `tests/conversion_test.zig`; zero Python, PyTorch, JS, or shell scripts; zero Mote/V1–V4 code).

> **EPISTEMIC & PROVENANCE STATEMENT**
> - **Clean-Room & Permissive Sources:** Uses exclusively Apache-2.0 `HuggingFaceTB/SmolLM2-135M` (`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`), Apache-2.0 `HuggingFaceTB/SmolLM2-360M` (`f8027fd0eaeea54caa13c31d31b9fdc459c38b49`), CC-BY-SA-3.0 WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`), and ODC-By FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) fetched directly in pure Zig via `std.http.Client` into gitignored `zig-out/hf-cache/`.
> - **Apples-to-Apples Held-Out Validation:** Every held-out `val_nll` and `val_ppl` below is evaluated strictly on the **exact same 32 held-out WikiText-2 validation windows × 64 tokens (`2,016` next-token targets, never seen in training)** used in [`CONVERSION_RESULTS.md`](CONVERSION_RESULTS.md) and [`SCALE_SMOL360.md`](SCALE_SMOL360.md), using token-only NLL (`PPL = exp(token_nll)`, never including `alpha * L_rec`).
> - **Honest Reporting:** All speedups, PPL trajectories, drift metrics, standalone CLI benchmarks, SHA-256 digests, and verbatim BPE completions are reported unedited from live Apple M5 Max execution. Remaining gaps vs. dense teachers trained on trillions of tokens are stated plainly.

---

## 1. Metal GPU Distillation Architecture & New MSL 4.0/4.1 Kernels

To eliminate all CPU bottlenecks at `V = 49,152` and `165.5M–428.2M` parameters, `kernels/photon_train.metal` and `src/metal/train_kernels.zig` add 8 independently authored FP32 MSL 4.0/4.1 compute kernels (compiled with `-O2 -fno-fast-math`, clean under both `-Dmetal-std=metal4.0` and `-Dmetal-std=metal4.1`):

1. **`batched_causal_attn_fwd_f32`**: 1 SIMD group (32 threads) per `(q_pos, head, seq)` with register-resident `Q`/`O` (`head_dim <= 256`) and threadgroup score caching (`seq_len <= 512`, online softmax fallback for arbitrary `seq_len`). Allows an **entire Transformer stack forward** (all 7/8 student layers or all 30/32 dense teacher layers + `lm_head`) to execute inside **1 single concurrent Metal `CommandBuffer`** with zero per-layer CPU-GPU syncs.
2. **`batched_causal_attn_bwd_dq_f32` & `batched_causal_attn_bwd_dkv_f32`**: Two race-free, atomic-free GQA attention backward dispatches exploiting the exact identity `dot_pd = dot(dO, O)` so an entire PHOTON stack backward executes inside **1 single concurrent Metal `CommandBuffer`**.
3. **`cross_entropy_topk_kl_f32`**: Fused GPU softmax + token NLL + top-K teacher KL + exact `d_logits` using Kahan summation over all `49,152` vocabulary entries (exact Convention P position-0 masking).
4. **`cross_entropy_full_kl_f32`**: Fused GPU softmax + token NLL + **exact full-49,152-vocab online teacher KL** (`student_logits[b, p]` aligned with `teacher_logits[b, p - 1]`), eliminating top-K truncation error and avoiding CPU readback of `[B*T, 49152]` logit tensors.
5. **`grad_norm_sq_f32`, `adamw_step_f32`, `zero_f32`**: GPU global L2 gradient-norm partial reduction and GPU decoupled differential-LR AdamW (with fused post-step gradient zeroing) allocating optimizer state strictly for unfrozen parameters under `TrainableMask`.
6. **Masked Freeze Enforcement**: `src/conversion/metal_distill.zig` skips `encodeMatmulGradW`, `encodeBiasGrad`, and weight-gradient RMSNorm dispatches (`encodeRmsNormBwdOptionalWeight`) for all frozen tensors, guaranteeing exact `0.0` gradients and cutting Phase 1 backward FLOPs in half.

### Gradient Parity Verification (`tests/conversion_test.zig`, Live Apple M5 Max)

All `94/94` tests pass (`zig build test --summary all`, live Apple M5 Max):
- `MetalTeacherRunner` dense teacher GPU forward logits, `evalTeacherTokenNllMetal`, and `computeEmpiricalLayerMeanMetal` match pure CPU `<= 1e-4`.
- **Phase 1 (`armBAdaptersOnly`)**: exact `0.0` gradients across every frozen backbone layer, `dec_embed`, and `lm_head`, with all trainable adapter gradients matching pure CPU `<= 1e-4`.
- **Phase 2 (`phase2FullBackbone`, both `unfreeze_vocab = false` and `unfreeze_vocab = true`)**: all parameter gradients under combined token CE + teacher KL (both top-K cache AND online full-vocab GPU teacher KL) + `alpha = 0.25` `L_rec` (`stop_grad_target = true`) match pure CPU `<= 1e-4`.
- **Zero Resource Leaks**: `device.accounting.live_buffer_count == 0` verified at teardown.

---

## 2. Corpus & Exact 1-Step GPU-vs-CPU Speedup on Apple M5 Max

### Multi-Million-Token Permissive Distillation Corpus (`zig-out/hf-cache/distill-corpus/`)

- **Training Split (`train_wt_*.json` + `train_fw_*.json`)**: 80 pages (`8,000` rows) `Salesforce/wikitext` (`wikitext-2-raw-v1` train, CC-BY-SA-3.0) + 45 pages (`4,500` rows) `HuggingFaceFW/fineweb-edu` (`sample-10BT` train, ODC-By) = **`5,363,290` BPE tokens** (`41,900` packed windows × `128`), tokenized in `0.11–0.13 s` across 16 CPU threads (`~48M tok/s`).
- **Held-Out Validation Split (`zig-out/hf-cache/wikitext2/val_0000..val_0200.json`)**: `22,464` BPE tokens (`32` non-overlapping windows × `64` = `2,016` targets, strictly disjoint from training).

### Measured 1-Step Speedup (`B = 16, T = 128`, `2,032` Targets/Step, Full Backbone Unfrozen, `-Doptimize=ReleaseFast`)

| Model (`V = 49,152`) | Pure-CPU 16-Thread Student Fwd+Bwd | Metal GPU Student Fwd+Bwd (`CE + L_rec`) | GPU-vs-CPU Speedup | NLL Abs Diff | Metal GPU Online Dense Teacher + Exact Full-49K-Vocab KL + Student Fwd+Bwd | Speedup vs CPU Student Alone |
|---|---:|---:|---:|---:|---:|---:|
| **`SmolPHOTON-135M-L2-U7`** (`165.5M` total, `108.9M` trainable) | `3,783.75 ms` (`537.0 tok/s`) | **`188.12 ms` (`10,801.8 tok/s`)** | **`20.11×`** | `1.01e-6` | **`324.35 ms` (`6,264.9 tok/s`)** | **`11.67×`** |
| **`SmolPHOTON-360M-L2-U8`** (`428.2M` total, `333.8M` trainable) | `13,770.27 ms` (`147.6 tok/s`) | **`655.87 ms` (`3,098.2 tok/s`)** | **`21.00×`** | `1.15e-5` | **`1,142.99 ms` (`1,777.8 tok/s`)** | **`12.05×`** |

---

## 3. Live Multi-Million-Token GPU Distillation Runs (Apple M5 Max)

### Exact Reproduction Commands

```sh
# Fetch multi-million-token permissive corpus (pure Zig std.http.Client)
zig build convert -Doptimize=ReleaseFast -- \
  --corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/distill-corpus \
  --fetch-wikitext-pages 80 --fetch-fineweb-pages 45 --fetch-only

# Run 1: SmolPHOTON-135M-L2-U7 (165.5M params, 3.05M tokens, 8m 02s)
zig build convert -Doptimize=ReleaseFast -- \
  --backend metal --preset smol135m \
  --hf-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-135M \
  --corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/distill-corpus \
  --val-corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2 \
  --out-dir /Users/sebastian/Developer/refract/zig-out/models \
  --out-name smolphoton-135m-gpu-distilled.rfrt \
  --seq-len 128 --eval-seq-len 64 --batch-size 16 --eval-windows 32 \
  --phase1-steps 250 --phase2-steps 1250 --phase2-full \
  --adapter-lr 0.003 --phase2-lr 0.0008 --backbone-lr-scale 0.25 \
  --lambda-ce 0.5 --lambda-kl 0.5 --temp 2.0 --alpha 0.25 \
  --log-every 125 --eval-every 250 --gen-tokens 64 --drift-tokens 32 --seed 42

# Run 2: SmolPHOTON-360M-L2-U8 (428.2M params, zero-drop 32L, 1.06M tokens, 9m 30s)
zig build convert -Doptimize=ReleaseFast -- \
  --backend metal --preset smol360m \
  --hf-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-360M \
  --corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/distill-corpus \
  --val-corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2 \
  --out-dir /Users/sebastian/Developer/refract/zig-out/models \
  --out-name smolphoton-360m-gpu-distilled.rfrt \
  --seq-len 128 --eval-seq-len 64 --batch-size 16 --eval-windows 32 \
  --phase1-steps 120 --phase2-steps 400 --phase2-full \
  --adapter-lr 0.003 --phase2-lr 0.0006 --backbone-lr-scale 0.25 \
  --lambda-ce 0.5 --lambda-kl 0.5 --temp 2.0 --alpha 0.25 \
  --log-every 50 --eval-every 100 --bench-speedup --gen-tokens 64 --drift-tokens 32 --seed 42
```

### 3.1 Held-Out WikiText-2 PPL Progression — `SmolPHOTON-135M-L2-U7` (`165.5M` Params)

| Stage / Milestone | Cumulative Distill Tokens | Trainable Params | Wall-Clock (Throughput) | Held-Out `val_nll` | Held-Out `val_ppl` | Held-Out `val_lrec` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Arm 0: Teacher `SmolLM2-135M`** | — | `0` | `1.70 s` (eval) | **`3.4861`** | **`32.658`** | — | Dense 30-layer reference (`2,016` targets) |
| **Arm A: Zero-Init Control** | `0` | `0` | `0.56 s` | `14.1917` | `1,456,764.880` | `0.8927` | SVD `enc_embed` + mean `start_latent` |
| *Prior CPU Arm B (Frozen Adapters)* | `70,560` | `9,740,160` | `104.79 s` (`673 tok/s`) | `8.7494` | `6,306.663` | `0.4233` | `C2-SMOL135M` 16-core CPU baseline |
| *Prior CPU Arm C (Selective 10L)* | `131,040` | `45,141,120` | `226.95 s` | `8.2976` | `4,014.054` | `0.3442` | `C2-SMOL135M` 16-core CPU baseline |
| **GPU Phase 1 (Frozen Adapters, 250 steps)** | `508,000` | `9,740,160` | `75.54 s` (`6,725 tok/s`) | `7.8835` | `2,653.189` | `0.2807` | Verified `frozen_max_delta = 0.00e0` |
| **GPU Phase 2 — Step 250 (All 28L Unfrozen)** | `1,016,000` | `108,862,848` | `+77.5 s` (`6,554 tok/s`) | `6.8666` | `959.71` | `0.1775` | Crosses `< 1,000` PPL at 1M tokens |
| **GPU Phase 2 — Step 500** | `1,524,000` | `108,862,848` | `+154.8 s` (`6,564 tok/s`) | `6.5140` | `674.49` | `0.1841` | Online full-49K-vocab teacher KL |
| **GPU Phase 2 — Step 750** | `2,032,000` | `108,862,848` | `+231.8 s` (`6,575 tok/s`) | `6.4313` | `621.00` | `0.1919` | Steady monotonic decrease |
| **GPU Phase 2 — Step 1000** | `2,540,000` | `108,862,848` | `+309.0 s` (`6,575 tok/s`) | `6.3595` | `577.96` | `0.1927` | Peak GPU mem `5.07 GB` (`4.72 GiB`) |
| **GPU Phase 2 — Step 1250 (Final)** | **`3,048,000`** | `108,862,848` | **`+387.37 s` (`6,557 tok/s`)** | **`6.3285`** | **`560.289`** | **`0.1856`** | **`7.16×` lower PPL than CPU Arm C (`4,014 -> 560`)** |

### 3.2 Held-Out WikiText-2 PPL Progression — `SmolPHOTON-360M-L2-U8` (`428.2M` Params, Zero-Drop 32L)

| Stage / Milestone | Cumulative Distill Tokens | Trainable Params | Wall-Clock (Throughput) | Held-Out `val_nll` | Held-Out `val_ppl` | Held-Out `val_lrec` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Arm 0: Teacher `SmolLM2-360M`** | — | `0` | `4.27 s` (eval) | **`3.2746`** | **`26.433`** | — | Dense 32-layer reference (`2,016` targets) |
| **Arm A: Zero-Init Control** | `0` | `0` | `1.81 s` | `13.6924` | `884,163.828` | `0.9344` | Zero-drop `32 = 4 × 8` partition |
| *Prior CPU Arm B (Frozen Adapters)* | `80,640` | `19,182,720` | `329.49 s` (`245 tok/s`) | `8.6215` | `5,549.528` | `0.3161` | `SCALE-SMOL360` 16-core CPU baseline |
| **GPU Phase 1 — Step 100 (Frozen Adapters)** | `203,200` | `19,182,720` | `85.0 s` (`2,392 tok/s`) | `7.8894` | `2,668.86` | `0.1949` | `2.08×` lower PPL than CPU Arm B |
| **GPU Phase 1 — Step 120 (Final P1)** | `243,840` | `19,182,720` | `102.04 s` (`2,390 tok/s`) | `7.9040` | `2,708.130` | `0.1859` | Verified `frozen_max_delta = 0.00e0` |
| **GPU Phase 2 — Step 100 (All 32L Unfrozen)** | `447,040` | `333,816,960` | `+99.8 s` (`2,035 tok/s`) | `7.1447` | `1,267.39` | `0.2817` | Full 32-layer unfreeze + full-KL |
| **GPU Phase 2 — Step 200** | `650,240` | `333,816,960` | `+199.7 s` (`2,035 tok/s`) | `6.8654` | `958.50` | `0.1843` | Crosses `< 1,000` PPL at 650K tokens |
| **GPU Phase 2 — Step 300** | `853,440` | `333,816,960` | `+299.2 s` (`2,038 tok/s`) | `6.7571` | `860.11` | `0.1974` | Peak GPU mem `10.85 GB` (`10.11 GiB`) |
| **GPU Phase 2 — Step 400 (Final)** | **`1,056,640`** | `333,816,960` | **`+399.33 s` (`2,035 tok/s`)** | **`6.6803`** | **`796.567`** | **`0.1767`** | **`6.97×` lower PPL than CPU Arm B (`5,550 -> 797`)** |

### 3.3 `HierGen` vs `RecGen` Rollout Drift & Exported Checkpoints (`is_synthetic_fixture = false`)

| Checkpoint (`/Users/sebastian/Developer/refract/zig-out/models/`) | Size (Bytes) | Exact Params | SHA-256 | Eager `HierGen` vs `RecGen` (`KL` / `Cos Dist` / `Agree`) | Formal `HierGenMeta` vs `RecGen` (`KL` / `Cos Dist` / `Agree`) |
|---|---:|---:|---|---|---|
| `smolphoton-135m-gpu-distilled.rfrt` | `661,963,488` | `165,485,952` | `2213a6e459c3992b8b58e6274ad23e59dff32949eb0e8ce6451ea4993efe1ae6` | `5.9867` / `0.0375` / `9.4%` | `3.6723` / **`0.0161`** / `37.5%` |
| `smolphoton-360m-gpu-distilled.rfrt` | `1,712,777,504` | `428,188,800` | `85c9fc915c452cb977bff79bd84708d8d2dc9f84738c1077ebc92f1e2f37cb50` | `4.1162` / **`0.0195`** / `37.5%` | **`1.3536`** / **`0.0076`** / **`75.0%`** |

### 3.4 Verbatim Side-by-Side BPE Completions (64 Greedy Tokens)

- **Prompt 1 (`"The history of science is"`):**
  - `SmolLM2-135M` Teacher: `"The history of science is a history of the search for truth. It is a history of the search for truth in the search for truth. It is a history of the search for truth in the search for truth.\n\nThe search for truth is a search for truth in the search for truth.\n\nThe search for truth is a search"`
  - `SmolPHOTON-135M` GPU-Distilled `HierGen`: `"The history of science is the most important of the world.\nThe first 1999, 1900, the 19900, 1999, 2000, 1999, 2000, 1999, 200"`
  - `SmolPHOTON-135M` GPU-Distilled `RecGen`: `"The history of science is the most important the 10 the 10 the first time of the first time of the first time of the same time, the first time of the first time of the same time, the same time, the first time of the same time, the same time, the same time, the first time of the"`
  - `SmolLM2-360M` Teacher: `"The history of science is a history of the struggle to understand the world. The history of science is the history of the struggle to understand the world. The history of science is the history of the struggle to understand the world.\n\nThe history of science is the history of the struggle to understand the world. The history of science is the history"`
  - `SmolPHOTON-360M` GPU-Distilled `HierGen`: `"The history of science is a very good to the other-\n- The first the same time.\n- The first the 19000, the 19000-\n- The first the 19000-\n- The 1999.\n- \" 1990"`
  - `SmolPHOTON-360M` GPU-Distilled `RecGen`: `"The history of science is a very good the 19 the same-time the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the"`
- **Prompt 2 (`"In the early twentieth century,"`):**
  - `SmolLM2-135M` Teacher: `"In the early twentieth century, the United States was a nation of immigrants. The majority of the population was of European descent, and the majority of the population was of European descent. The majority of the population was of European descent. The majority of the population was of European descent. The majority of the population was of European descent. The majority of the"`
  - `SmolPHOTON-135M` GPU-Distilled `HierGen`: `"In the early twentieth century, and the 1990, the 1990, 1900, the 19900, 1999, 2000, the 1990, the 1990, 2000, 19"`
  - `SmolPHOTON-135M` GPU-Distilled `RecGen`: `"In the early twentieth century, and the of the 1 the 19 the 19 the first time of the first time of the first time of the first time of the first time of the same time, the same time, the first time of the first time of the same time, the same time, the first time of the same"`
  - `SmolLM2-360M` Teacher: `"In the early twentieth century, the United States was a nation of immigrants. The country was founded by immigrants from all over the world. The United States was a melting pot of cultures and people. The country was a place where people from all over the world came to live.\n\nThe United States was a place where people from all over the world"`
  - `SmolPHOTON-360M` GPU-Distilled `HierGen`: `"In the early twentieth century, and the the 19000, the 19000-1999.\n- The 199000, 199000, 199000, 199000, 19900"`
  - `SmolPHOTON-360M` GPU-Distilled `RecGen`: `"In the early twentieth century, and the the 19 the same-time the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the 19 the "`

---

## 4. Standalone `./zig-out/bin/refract` Live Apple M5 Max Evaluation

Both exported GPU-distilled checkpoints were verified end-to-end with the standalone `ReleaseFast` `./zig-out/bin/refract` binary (`otool -l`: `minos 26.0`, `sdk 27.2`):

### 4.1 `refract inspect` & `refract parity --mode recgen --max-tokens 16 --release-lower-encoders`

| Checkpoint | `inspect` Status (`Tensors` / `Params`) | `parity` Status | `max_abs_logit_err` (tol `1.0e-4`) | `lower_encoder_decode_dispatches` | Physical Live Driver Release (`[MTLDevice currentAllocatedSize]`) |
|---|---|---|---|---:|---|
| `smolphoton-135m-gpu-distilled.rfrt` | **`VALID`** (`267` / `165,485,952`, `is_synthetic_fixture=false`) | **`PASS`** (`16/16` match, `counters_match=true`) | **`7.439e-5`** (`prefill=3.242e-5`, `decode=7.439e-5`) | **`0`** | `690,733,056 -> 541,261,824 B` (**`-149.47 MB` / `-142.55 MiB`**) |
| `smolphoton-360m-gpu-distilled.rfrt` | **`VALID`** (`303` / `428,188,800`, `is_synthetic_fixture=false`) | **`PASS`** (`16/16` match, `counters_match=true`) | **`5.150e-5`** (`prefill=2.575e-5`, `decode=5.150e-5`) | **`0`** | `1,766,703,104 -> 1,362,935,808 B` (**`-403.77 MB` / `-385.06 MiB`**) |

### 4.2 `refract generate --mode recgen --backend metal --max-tokens 64 --release-lower-encoders --stats`

| Model / Quantization / Prompt | Compression (`Overall` / `Linear`) | NAX `w8a16` Dispatches | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | `lower_encoder_decode_dispatches` | Live Driver Mem (After Release) | Driver Freed at Release |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **135M `f32`** (5-tok prompt) | `1.00×` / `1.00×` | `0` | `10.801` | `462.9` | `397.1` | **`0`** | `541,261,824 B` (`516.19 MiB`) | `-149,471,232 B` (`-142.55 MiB`) |
| **135M `i8`** (5-tok prompt) | `2.43×` / `3.98×` | `0` | `14.090` | `354.9` | **`481.0`** | **`0`** | **`226,066,432 B`** (`215.59 MiB`) | `-75,284,480 B` (`-71.80 MiB`) |
| **135M `i8-nax16`** (5-tok prompt) | `2.43×` / `3.98×` | `0` | `12.200` | `409.8` | `448.2` | **`0`** | `226,082,816 B` (`215.61 MiB`) | `-75,284,480 B` (`-71.80 MiB`) |
| **135M `i8-nax16`** (196-tok prompt) | `2.43×` / `3.98×` | **`99`** | **`7.387`** | **`26,534.1`** | `447.8` | **`0`** | `226,082,816 B` (`215.61 MiB`) | `-75,284,480 B` (`-71.80 MiB`) |
| **360M `f32`** (5-tok prompt) | `1.00×` / `1.00×` | `0` | `15.255` | `327.8` | `307.0` | **`0`** | `1,362,935,808 B` (`1,299.80 MiB`) | `-403,767,296 B` (`-385.06 MiB`) |
| **360M `i8`** (5-tok prompt) | `2.82×` / `3.99×` | `0` | `21.019` | `237.9` | `313.1` | **`0`** | **`492,519,424 B`** (`469.70 MiB`) | `-168,116,224 B` (`-160.32 MiB`) |
| **360M `i8-nax16`** (5-tok prompt) | `2.82×` / `3.99×` | `0` | `24.346` | `205.4` | `291.2` | **`0`** | `492,552,192 B` (`469.73 MiB`) | `-168,116,224 B` (`-160.32 MiB`) |
| **360M `i8-nax16`** (196-tok prompt) | `2.82×` / `3.99×` | **`113`** | **`18.385`** | **`10,660.6`** | **`544.8`** | **`0`** | `492,552,192 B` (`469.73 MiB`) | `-168,116,224 B` (`-160.32 MiB`) |

---

## 5. Honest Remaining Gap Analysis

1. **Major Step-Change from Pure-Zig Metal GPU Acceleration:** Moving dense teacher forward, full-stack student forward/backward (including GPU causal GQA attention), exact 49,152-vocab CE+KL loss, and differential-LR AdamW onto Apple M5 Max delivered **`20.11×` (135M) and `21.00×` (360M)** student step speedups (`11.67×–12.05×` even with full online dense teacher + exact full-vocab KL). In `< 10` minutes per model, held-out WikiText-2 PPL fell **`7.16×`** on 135M (`4,014.05 -> 560.29`) and **`6.97×`** on 360M (`5,549.53 -> 796.57`), while recursive consistency `val_lrec` dropped to **`0.1856` (135M)** and **`0.1767` (360M)** with `HierGenMeta`-vs-`RecGen` cosine distance down to **`0.0076`** (`75.0%` exact greedy token agreement) on the 428.2M model.
2. **Remaining Quality Gap vs. Dense Teachers:** `SmolPHOTON-135M` (`560.29` vs. `32.66`, `17.2×` teacher PPL) and `SmolPHOTON-360M` (`796.57` vs. `26.43`, `30.1×` teacher PPL) still show a substantial perplexity gap and repetitive greedy phrases (`"the first time of the same time..."`, `"the 19..."`) after `1.06M–3.05M` distillation tokens. Notably, both validation curves were **still descending cleanly** at the end of our ~8–9.5 min budget (`959.7 -> 674.5 -> 621.0 -> 578.0 -> 560.3` on 135M; `1,267.4 -> 958.5 -> 860.1 -> 796.6` on 360M).
3. **Why `1M–3M` Tokens Is Only ~0.2%–0.6% of Full Continued Pretraining:** Dense-to-PHOTON conversion requires retraining the entire `4×` / `16×` hierarchical latent bottleneck (`enc[1..2]`, `chunker[2]`, `conv[1..2]`, `dec[2..1]`) to transmit semantic state across chunk boundaries. Achieving near-teacher (`< 1.5×` teacher PPL) fluent open-domain English will require scaling this exact Metal GPU pipeline to **`50M–500M` streaming tokens** (feasible overnight on M5 Max, especially by adding BF16/FP16 Metal 4 NAX training GEMMs for another ~`3–4×` speedup) and unfreezing `dec_embed`/`lm_head` once token volume exceeds `50M+` unique tokens.
