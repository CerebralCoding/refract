# C2-FAST-CONVERT: Fast 3-Stage Conversion Engine (Flash-SDPA Causal Training, Ridge Adapter Init, U-Net & L=1 Mapping, Stage-0 Hidden Alignment, GPU Top-64 KL) & Apples-to-Apples `SmolLM2-135M` Ablation Suite

**Task ID:** `C2-FAST-CONVERT`  
**Date:** 2026-12-08  
**Base Commit:** `edec0dc` (`main`, `macOS 26.0+` arm64, `minos 26.0`, MSL 4.0 & MSL 4.1)  
**Implementation:** Pure Zig `0.17.1` + native Apple Metal (`kernels/photon_train.metal`, `src/metal/train_kernels.zig`, `src/conversion/{init,calibrate,metal_distill,cli,mod}.zig`, `tests/{metal_train_test,conversion_test}.zig`; zero Python, PyTorch, JS, or shell scripts; zero Mote/V1–V4 code).

> **EPISTEMIC & PROVENANCE STATEMENT**
> - **Clean-Room & Permissive Sources:** Reuses exclusively cached Apache-2.0 `HuggingFaceTB/SmolLM2-135M` (`zig-out/hf-cache/SmolLM2-135M/`), the permissive `30,765,556`-token WikiText-2 + FineWeb-Edu training corpus (`zig-out/hf-cache/distill-corpus-25m/`), and the exact held-out WikiText-2 validation split (`zig-out/hf-cache/wikitext2/`, `32` windows × `64` = `2,016` next-token targets, strictly disjoint from training). No weights, corpora, or `.rfrt` binaries are committed to git.
> - **Strict Apples-to-Apples Evaluation:** Every initial, post-Ridge, post-Stage-0, and final `val_nll` and `val_ppl` is evaluated in **exact FP32** on the exact same `2,016` held-out WikiText-2 targets used in [`CONVERSION_RESULTS.md`](CONVERSION_RESULTS.md), [`GPU_DISTILLATION.md`](GPU_DISTILLATION.md), and [`NAX_DISTILLATION.md`](NAX_DISTILLATION.md) using token-only NLL (`PPL = exp(token_nll)`, never including `alpha * L_rec`).
> - **Honest Reporting (Wins & Negative Results):** All speedups, ablation winners, **negative results** (including the Ridge Init step-0 regression on U-Net `conv[1]` and the small `+2.1%` speed / higher-PPL trade-off of truncated `topk64` vs Flash-SDPA `full` KL), standalone CLI metrics, SHA-256 digests, and unedited verbatim BPE completions are reported directly from live Apple M5 Max runs.

---

## 1. Architecture & Kernel Upgrades

### 1.1 Independently Authored MSL 4.0 / 4.1 Training Kernels (`kernels/photon_train.metal` + `src/metal/train_kernels.zig`)

Compiled cleanly under BOTH `-Dmetal-std=metal4.0` (default `macOS 26.0+`, `minos 26.0`) and `-Dmetal-std=metal4.1`:

1. **`batched_causal_attn_fwd_f32` (`simdgroup_float8x8` Causal FlashAttention-2):**
   - Tiled `B_r = 32, B_c = 32` causal FlashAttention-2 (4 SIMD-groups / 128 threads per query tile) for `head_dim <= 64`, skipping strictly future K/V blocks (`k_block > q_max`) entirely, supporting GQA (`n_heads / n_kv_heads`) and both `save_probs == 0` (teacher & Stage-0 forward, zero `P` materialization) and `save_probs == 1` (student backward exact probability export). Clean scalar fallback preserved for `head_dim > 64`.
   - Verified `<= 1e-4` FP32 parity against CPU causal attention across GQA, `head_dim = 16, 48, 64` (+ `80` scalar fallback), and non-power-of-2 sequence lengths (`T = 5, 13, 19, 37, 65`).
2. **`hidden_mse_cosine_loss_f32`:**
   - Computes `w_mse * MSE(H_s, H_t) + w_cos * (1 - cos(H_s, H_t))` and exact analytical `dH_s` directly on GPU, supporting Convention-P position alignment (`skip_last_pos`) and chunk-boundary auxiliary taps, **skipping `[B*T, 49152]` `lm_head` forward/backward and 49K softmax completely during Stage 0**.
   - Verified `<= 1e-3` against central finite differences in `tests/metal_train_test.zig`.
3. **`topk_extract_f32`:**
   - Buffered 128-element parallel bitonic merge extracting exact top-`K` (`K <= 64`) teacher logit IDs and values (or temperature-scaled softmax probabilities) per row directly on GPU with **zero CPU readback of `[B*T, 49152]`**, feeding `cross_entropy_topk_kl_f32`.
   - Verified exact Top-K match up to `V = 49,152, K = 64` in `tests/metal_train_test.zig`.

### 1.2 Layer Mapping (`sequential | unet`), `smol135m-l1` Preset & Closed-Form Ridge Adapter Init (`src/conversion/{init,metal_distill,cli}.zig`)

- **`--layer-map <sequential|unet>` (for `L=2, C=[4,4]`):**
  - `sequential`: `enc[1] = 0..6`, `enc[2] = 7..13`, `dec[2] = 16..22`, `dec[1] = 23..29` (`2` middle layers `14..15` dropped).
  - `unet`: places early lexical/syntactic + late output teacher layers directly in `dec[1] = {0, 1, 2, 26, 27, 28, 29}`, with middle layers in `enc[1] = 3..9`, `enc[2] = 10..16`, `dec[2] = 17..23` (`2` dropped, generalized cleanly for arbitrary teacher depth).
- **`--preset smol135m-l1` (`L=1, C=[4], R=[2]`):**
  - `D_0_enc = 144, D = 576`, `enc[1] = 0..14` (15L), `dec[1] = 15..29` (15L) — **exact `30` teacher layers, `0` dropped layers**, exact parameter count `170,570,304` (`7,744,320` adapter params).
- **`--ridge-init` (`--ridge-windows 64 --ridge-lambda 0.01`):**
  - Runs `64` calibration windows through `MetalTeacherRunner` to collect empirical `(chunk_input, teacher_target_hidden)` pairs and solves exact centered FP64 Cholesky ridge regression `(X_c^T X_c + λI)^-1 X_c^T Y_c` (`solveRidgeRegression` with `@Vector(4, f64)` SIMD) to initialize `chunker[2]` and `conv[1..L]` prior to SGD Step 1.
- **Stage 0 (`--stage0-steps N`, `--stage0-lr`, `--stage0-aux-weight`):**
  - `MetalTeacherRunner.forwardBatchHiddenStates()` exports `H_t[e1]`, `H_t[e2]`, `H_t[d2]`, and `H_t[final]` in a single BF16-NAX + Flash-SDPA CommandBuffer (no `lm_head`).
  - `MetalDistillEngine.forwardBackwardBatchHiddenAlign()` matches `dec[1]` pre-`lm_head` hidden states onto `H_t[final]` (MSE + cosine) + chunk-boundary intermediate taps + `alpha * L_rec`, skipping `lm_head` and 49K logits/gradients entirely. Verified `<= 1e-4` CPU-vs-Metal gradient parity for both `L=2` and `L=1` (`live_buffer_count == 0`).
- **Stage 1 (`--stage1-steps M`, `--kl-mode <topk64|full>`):**
  - End-to-end CE + Teacher KL (`topk64` GPU fast path via `MetalTeacherRunner.forwardBatchTopK()` or exact `full` 49K KL) + `alpha = 0.25` `L_rec` (`stop_grad_target = true`). Verified `<= 1e-4` CPU-vs-Metal parity.

---

## 2. Live Apple M5 Max Speedup Benchmarks (`B=32, T=256`, `8,160` Targets/Step)

Measured on Apple M5 Max (`-Doptimize=ReleaseFast`, `SmolPHOTON-135M-L2-U7`, `165,485,952` all parameters trainable including vocab) via `--bench-only` and compared directly against [`NAX_DISTILLATION.md`](NAX_DISTILLATION.md):

| Benchmark Path (`135M`, `B=32, T=256`, `8,160` targets/step) | Prior `NAX_DISTILLATION.md` (Old SDPA) | `C2-FAST-CONVERT` (Flash-SDPA + New Kernels) | Speedup vs Prior | Speedup vs 16-Core CPU |
|---|---:|---:|---:|---:|
| **16-Core CPU Student Fwd+Bwd** | `19,917.53 ms` (`409.7 tok/s`) | `18,073.98 ms` (`451.5 tok/s`) | — | `1.00×` |
| **Metal FP32 Student (`CE+L_rec`)** | `875.22 ms` (`9,323.4 tok/s`) | `872.68 ms` (`9,350.5 tok/s`, `nll_diff=7.73e-6`) | `1.00×` | `20.71×` |
| **Metal FP32 Online Teacher + Full-KL + Bwd** | `1,974.50 ms` (`4,132.7 tok/s`) | **`1,327.36 ms` (`6,147.5 tok/s`)** | **`1.49×`** | `13.62×` |
| **Metal BF16-NAX Student (`CE+L_rec`)** | `240.76 ms` (`33,893.1 tok/s`) | **`181.11 ms` (`45,056.7 tok/s`)** | **`1.33×`** | `99.80×` |
| **Metal BF16-NAX Online Teacher + Full-KL + Bwd** | `449.21 ms` (`18,165.1 tok/s`) | **`272.12 ms` (`29,986.6 tok/s`)** | **`1.65×`** | `66.42×` |
| **Metal BF16-NAX Online Teacher + Top-64 GPU KL + Bwd** | — | **`266.47 ms` (`30,622.1 tok/s`)** | **`1.69×` vs old full-KL** (`1.021×` vs new full-KL) | `67.83×` |
| **Metal BF16-NAX Stage-0 Hidden Alignment (NO `lm_head`)** | — | **`202.67 ms` (`40,261.8 tok/s`)** | **`2.22×` vs old full-KL** (`1.34×` vs new full-KL) | **`89.18×`** |

### Sustained End-to-End Training Throughput vs `NAX_DISTILLATION.md` (`14,361 tok/s`)

| Stage / Architecture | Sustained Throughput | Ratio vs Prior `14,361 tok/s` |
|---|---:|---:|
| **`L=2` Stage-0 Hidden Alignment (NO `lm_head`)** | **`39,051` – `39,148 tok/s`** | **`2.72×` – `2.73×`** |
| **`L=2` Stage-1 Top-64 GPU KL + Flash-SDPA** | **`29,236` – `29,339 tok/s`** | **`2.04×`** |
| **`L=1` (`15L/15L`, `170.6M`) Stage-0 Hidden (NO `lm_head`)** | **`28,433 tok/s`** | **`1.98×`** |
| **`L=1` (`15L/15L`, `170.6M`) Stage-1 Top-64 GPU KL** | **`22,832 tok/s`** | **`1.59×`** |

> **Key Speedup Finding:** Upgrading `batched_causal_attn_fwd_f32` to tiled `simdgroup_float8x8` Causal FlashAttention-2 delivered the bulk of the Stage-1 gain (**`1.65×` 1-step**, **`2.04×` sustained**). Skipping `lm_head` + 49K softmax in Stage 0 unlocked an additional **`1.34×`** (**`40,262 tok/s`** peak, **`39,148 tok/s`** sustained). By contrast, GPU `topk64` extraction saved only **`5.65 ms/step` (`+2.1%`, `266.47 ms` vs `272.12 ms`)** over Flash-SDPA `full` 49K KL because BF16-NAX `lm_head` and fused GPU 49K softmax are already fast on Apple M5 Max.

---

## 3. Controlled Apples-to-Apples `SmolLM2-135M` Ablation Suite (`12.24M` Tokens Each)

All three ablations share identical corpus (`30,765,556` tokens), identical held-out FP32 validation (`2,016` targets, Teacher `SmolLM2-135M` `val_nll = 3.4862`, **`val_ppl = 32.661`**), identical `seed = 42`, `B = 32, T = 256`, Ridge Init (`64` windows, `λ = 0.01`), Stage 0 (`500` steps = `4.08M` tok, `lr = 0.0015`, `aux = 0.05`), and Stage 1 (`1000` steps = `8.16M` tok, `kl = topk64`, `lr = 0.0008`, `backbone_lr_scale = 0.25`, `--unfreeze-vocab`, `vocab_lr_scale = 0.15`, `alpha = 0.25`).

### 3.1 Step-0 Ridge Adapter Init Results (Wins & Honest Negative Result)

| Ablation | Adapter Fit MSE (`before -> after`, `64` windows) | Ridge Fit Time | Zero-Init FP32 `val_ppl` | Post-Ridge FP32 `val_ppl` | Step-0 Effect |
|---|---|---:|---:|---:|---|
| **A (`L=2 sequential`)** | `chunker[2] 12.6225->0.0085`, `conv[2] 22.3185->5.4406`, `conv[1] 84.0571->63.8439` | `4.55 s` | `1,356,458.684` | **`57,018.419`** | **WIN: `23.79×` lower PPL** |
| **B (`L=2 unet`)** | `chunker[2] 14.2436->0.1179`, `conv[2] 25.1504->5.9673`, `conv[1] 117.6763->88.0546` | `4.63 s` | `242,196.459` | `371,606.456` | **NEGATIVE RESULT: `1.53×` higher PPL** *(cross-depth scale mismatch: layer-23 `conv[1]` output projected into layer-0 input of `dec[1]` before SGD)* |
| **C (`L=1 15L/15L`)** | `conv[1] 20.0971->15.5196` | `2.10 s` | `200,756.231` | **`106,651.785`** | **WIN: `1.88×` lower PPL** |

### 3.2 Controlled `12.24M`-Token Comparison (Ablations A vs B vs C)

| Metric (Exact FP32 Held-Out `2,016` Targets) | **Ablation A** (`L=2 sequential`) | **Ablation B** (`L=2 unet`) | **Ablation C** (`L=1 C=[4] 15L/15L`) |
|---|---:|---:|---:|
| **Total Params / Dropped Teacher Layers** | `165,485,952` / `2` | `165,485,952` / `2` | `170,570,304` / **`0`** |
| **Zero-Init FP32 `val_ppl`** | `1,356,458.684` | `242,196.459` | `200,756.231` |
| **Post-Ridge FP32 `val_ppl`** | `57,018.419` | `371,606.456` | `106,651.785` |
| **Stage 0 (`4.08M` tok, NO `lm_head`) Speed / Time** | `39,051 tok/s` (`104.48 s`) | `39,148 tok/s` (`104.22 s`) | `28,433 tok/s` (`143.50 s`) |
| **Stage 0 Step 250 `val_ppl`** | `4,847.00` | `3,943.46` | `3,857.15` |
| **Post-Stage-0 FP32 `val_ppl` (`val_lrec`)** | `2,424.945` (`0.0708`) | `2,115.426` (`0.0534`) | **`1,640.546`** (`0.0000`) |
| **Stage 1 (`8.16M` tok, `kl=topk64`) Speed / Time** | `29,339 tok/s` (`278.13 s`) | `29,236 tok/s` (`279.11 s`) | `22,832 tok/s` (`357.39 s`) |
| **Stage 1 Step 250 / 500 / 750 `val_ppl`** | `950.59` / `655.43` / `544.34` | `809.91` / `587.43` / `500.94` | `702.46` / `436.51` / `381.44` |
| **Final `12.24M` FP32 `val_nll` / `val_ppl`** | `6.3301` / `561.236` | `6.1884` / **`487.090`** *(wins `L=2` by `-74.15` / `-13.2%`)* | `5.9349` / **`377.988`** *(overall winner: `-109.1` vs B, `-183.2` vs A)* |
| **Final `val_lrec`** | `0.1174` | `0.1284` | `0.0000` |
| **Total Wall-Clock** | `406.10 s` (`6m 46s`) | `406.94 s` (`6m 47s`) | `518.47 s` (`8m 38s`) |
| **Rollout Drift (`HierGen vs RecGen`)** | `KL=4.6120 cos=0.0144 agree=31.3%` | `KL=9.9692 cos=0.0249 agree=9.4%` | N/A (`L=1 D_0_enc!=D`; `HierGen vs HierGenMeta` **`KL=0.0000 agree=100.0%`**) |
| **Rollout Drift (`HierGenMeta vs RecGen`)** | `KL=2.9345 cos=0.0069 agree=46.9%` | `KL=2.7569 cos=0.0196 agree=75.0%` | Exact `0.0000` / `100.0%` |

---

## 4. Winning `L=2` Final Push (`smolphoton-135m-fast-l2.rfrt`) & Comparison vs Prior `NAX_DISTILLATION.md`

Resuming from the winning `L=2` ablation checkpoint (**Ablation B `L=2 unet`**, `487.090` PPL at `12.24M` tokens) for `1,500` additional Stage-1 steps (`+12.24M` tokens, `24.48M` cumulative; `stage1_lr = 0.0010`, `backbone_lr_scale = 0.35`, `--unfreeze-vocab`, `vocab_lr_scale = 0.15`, `kl = topk64`, `seed = 1042`):

| Stage / Milestone (`SmolPHOTON-L2-U7-UNet`) | Cumulative Tokens | Sustained Speed / Step Time | Held-Out FP32 `val_nll` | Held-Out FP32 `val_ppl` | `val_lrec` |
|---|---:|---:|---:|---:|---:|
| **Zero-Init (`unet`)** | `0` | `0.49 s` | `12.3975` | `242,196.459` | `0.9008` |
| **Post-Ridge-Init (`64` win)** | `0` | `4.63 s` | `12.8256` | `371,606.456` | `0.8758` |
| **Stage 0 (`500` steps, NO `lm_head`)** | `4,080,000` | `39,148 tok/s` (`104.22 s`) | `7.6570` | `2,115.426` | `0.0534` |
| **Stage 1 Ablation B (`1000` steps, `topk64`)** | `12,240,000` | `29,236 tok/s` (`279.11 s`) | `6.1884` | `487.090` | `0.1284` |
| **Final Push Step 250 (`+2.04M`)** | `14,280,000` | `29,062 tok/s` (`70.2 s`) | `6.0544` | `425.99` | `0.2010` |
| **Final Push Step 500 (`+4.08M`)** | `16,320,000` | `29,129 tok/s` (`140.1 s`) | `5.8179` | `336.25` | `0.2314` |
| **Final Push Step 750 (`+6.12M`)** | `18,360,000` | `29,205 tok/s` (`209.6 s`) | `5.7111` | `302.19` | `0.2403` |
| **Final Push Step 1000 (`+8.16M`)** | `20,400,000` | `29,258 tok/s` (`278.9 s`) | `5.5850` | `266.40` | `0.2494` |
| **Final Push Step 1250 (`+10.20M`)** | `22,440,000` | `29,304 tok/s` (`348.1 s`) | `5.5497` | `257.17` | `0.2450` |
| **Final Push Step 1500 (Exported FP32 Eval)** | **`24,480,000`** | **`29,248 tok/s` (`418.48 s`)** | **`5.5452`** | **`256.004`** | **`0.2403`** |

### Honest Wall-Clock & Sample-Efficiency Comparison vs `NAX_DISTILLATION.md` (`23.45M -> 202.22` PPL)

- **Wall-Clock Speedup:** Total cumulative training time for `smolphoton-135m-fast-l2.rfrt` (`24.48M` tokens) was **`801.81 s` (`13.36 min`)** vs **`1,883.4 s` (`31.39 min`)** for the `23.45M`-token `NAX_DISTILLATION.md` pipeline (**`2.35×` faster wall-clock**). To reach **`~256` PPL**, the new pipeline took **`13.36 min`** vs **`17.21 min`** (`462.9s` FP32 + `569.4s` BF16-NAX Step 1000 -> `258.39` PPL) in `NAX_DISTILLATION.md` (**`1.29×` faster wall-clock to target PPL**).
- **Honest Negative Result on `topk64` vs `full` KL Sample Efficiency:** At matched ~`24M` total tokens, `smolphoton-135m-fast-l2.rfrt` reached **`256.00` PPL** (`4.08M` Stage-0 + `20.40M` `topk64` KL) whereas `NAX_DISTILLATION.md` reached **`202.22` PPL** (`23.45M` exact **full-49,152-vocab** KL). Two factors explain the gap: (1) truncating teacher KL to top-64 discards gradient signal from the `49,088`-token probability tail while saving only `+2.1%` step time (`266.5 ms` vs `272.1 ms`) over Flash-SDPA `full` KL; and (2) `L=2 unet` with higher Stage-1 LR (`0.0010 / 0.35×`) had slightly higher `val_lrec` (`0.2403` vs `0.1911`) and `HierGenMeta` drift (`4.74` vs `1.12`).
- **Actionable Recommendation:** Use **Flash-SDPA (`29,987 tok/s`) + Stage-0 Hidden Alignment (`39,148 tok/s`, short warmup) + `unet` (for `L=2`) or `smol135m-l1` (for highest quality at `C=4`) + `--kl-mode full`** in Stage 1 to get BOTH the `2×` Flash-SDPA speedup AND exact full-vocabulary teacher KL convergence.

---

## 5. Exported Models & Live Standalone `./zig-out/bin/refract` Verification (Apple M5 Max)

Both final checkpoints reside in gitignored `/Users/sebastian/Developer/refract/zig-out/models/` with `is_synthetic_fixture = false` and `validation_status: VALID`:

| Exported Model | Bytes | Exact Params | SHA-256 | CLI `inspect` | CLI `parity` (FP32 CPU vs Metal, `tol=1e-4`) | CLI `generate` (`i8` / `i8-nax16`, `64` tok) | Live Metal Driver Memory |
|---|---:|---:|---|---|---|---|---|
| `smolphoton-135m-fast-l2.rfrt` (`L=2 unet`, `256.00` PPL) | `661,963,488` | `165,485,952` | `1d646e3f9350a590874be561a194c1396a678b466ca6acc86a3a1c9ee80f8630` | `VALID`, `lower=127.4 MB (65t)`, `core=534.5 MB (202t)` | **PASS** (`recgen --release-lower-encoders`, `err=6.676e-5`, `0` lower disp., `driver 690.7->541.3 MB`) | **`1,072.8 tok/s`** (`i8`, `ttft=4.23 ms`) / **`1,058.6 tok/s`** (`i8-nax16` 5-tok) / **`1,062.2 tok/s`** (`i8-nax16` 94-tok, `prefill=7,313.8 tok/s`, `nax_w8a16=49`) | **`226.1 MB`** (`215.6 MiB`) after **`-75.3 MB`** lower-encoder release (`0` lower decode dispatches) |
| `smolphoton-135m-fast-l1.rfrt` (`L=1 15L/15L`, `377.99` PPL) | `682,301,856` | `170,570,304` | `555d2974c4686a2ded14ad6a69880221a8aeb86687d56e13755064d8094efeb0` | `VALID`, `lower=0 B (0t)`, `core=682.3 MB (278t)` | **PASS** (`hiergen`, `err=8.106e-5`, `match=true`, `counters_match=true`) | **`626.8 tok/s`** (`i8`, `ttft=10.54 ms`) / **`609.5 tok/s`** (`i8-nax16`, `ttft=12.52 ms`) | **`326.1 MB`** (`311.0 MiB`, `2.46×` overall / `3.98×` linear compression) |

*(Note: Per `PHOTON_SPEC §5.1 Step 3`, `.rec_gen` is prohibited for `L=1` when `D_0_enc = 144 != D = 576`; `smolphoton-135m-fast-l1.rfrt` runs in `--mode hiergen`, whereas `smolphoton-135m-fast-l2.rfrt` runs in `--mode recgen --release-lower-encoders`.)*

---

## 6. Unedited Verbatim BPE Completions (64 Greedy Tokens)

- **Prompt 1 (`"The history of science is"`):**
  - `SmolLM2-135M` Teacher (`32.66` PPL): `"The history of science is a history of the search for truth. It is a history of the search for truth in the search for truth. It is a history of the search for truth in the search for truth.\n\nThe search for truth is a search for truth in the search for truth.\n\nThe search for truth is a search"`
  - `Ablation A` (`L=2 seq`, `561.24` PPL) `HierGen`: `"The history of science is a major part of the world.\n\nThe first of the 19th century, the first time, the first of the 19th century, the first of the 19th century, the first of the 19th century, the first of the 19th century, the first of the 19"`
  - `Ablation B` (`L=2 unet`, `487.09` PPL) `HierGen`: `"The history of science is a very important of the most important of the world.\n\nThe first is the first time of the most important of the world’s own.\n\nThe first thing is a great deal of the world.\n\nThe first story is a story of the most important of the world.\n\nThe first story"`
  - **`smolphoton-135m-fast-l2.rfrt`** (`L=2 unet` final push, `256.00` PPL) `HierGen`: `"The history of science is a very important aspect of the human and cultural context.\n\nThe first book is a book, the author of the 19th century, the most famous of the 19th century, the 19th century, the first book, and the other works of the 19th century,"`
  - **`smolphoton-135m-fast-l2.rfrt`** (`L=2 unet` final push, `256.00` PPL) `RecGen` (FP32): `"The history of science is a very important the most important aspects the most important of the most important of the 19 the 19 the 19 the most important of the 19 the 19 the 19 the most important of the 19 the 19 the 19 the most important of the"`
  - **`smolphoton-135m-fast-l1.rfrt`** (`L=1 15L/15L`, `377.99` PPL) `HierGen` (FP32): `"The history of science is a very important way to understand the way we can use the way to make the best way to do.\n\n\n- The first step is to make you to know what is the most important, and the most important things that you are not going to do.\n\n- What is the most important thing to do"`
  - **`smolphoton-135m-fast-l1.rfrt`** (`L=1 15L/15L`, `377.99` PPL) standalone CLI `HierGen` (`i8` / `i8-nax16`): `"The history of science is a very important and effective way to make the most important and effective way to be able to understand the problem.\n\n- The goal of the project is a great way to be able to understand the problem.\n- The goal of the students in the classroom, the students are able to learn the questions.\n-"`
- **Prompt 2 (`"In the early twentieth century,"`):**
  - `SmolLM2-135M` Teacher (`32.66` PPL): `"In the early twentieth century, the United States was a nation of immigrants. The majority of the population was of European descent, and the majority of the population was of European descent. The majority of the population was of European descent. The majority of the population was of European descent. The majority of the population was of European descent. The majority of the"`
  - **`smolphoton-135m-fast-l2.rfrt`** (`256.00` PPL) `HierGen`: `"In the early twentieth century, the 19th century, the 19th century, the first of the 19th century, the 19th century, the first of the 19th century, the first of the 19th century, the first of the 19th century, the most important"`
  - **`smolphoton-135m-fast-l1.rfrt`** (`377.99` PPL) `HierGen`: `"In the early twentieth century, the first of the most important, the most important, the most important, the most important, the most important, the most important, the most important, the most important, the most important, the most important, the most important, the most important, and the development of the world.\nThe"`

---

## 7. Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`minos 26.0`, native Apple frameworks only via `otool -l` & `otool -L`)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (Apple M5 Max): **118/118 tests passed**, `live_buffer_count == 0`, including Causal Flash-SDPA parity (`<= 1e-4`), `hidden_mse_cosine_loss_f32` finite-diff (`<= 1e-3`), `topk_extract_f32` exact top-64 up to `V = 49,152`, `unet` & `smol135m-l1` parameter/layer-map accounting, closed-form Ridge Init synthetic + Metal `L=2`/`L=1`, Stage-0 hidden-state alignment CPU-vs-Metal gradient parity (`<= 1e-4`), and online GPU Top-64 KL parity (`<= 1e-4`).
