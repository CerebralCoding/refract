# C2-SMOL135M / C3-EVAL: Pure-Zig/Metal Conversion of SmolLM2-135M to Refract `RFRT` v1 PHOTON & Live Apple M5 Max Evaluation

**Task ID:** `C2-SMOL135M` (`C2-EXP` + `C3-EVAL`)  
**Date:** 2026-12-08  
**Design Reference:** [`research/CONVERSION_DESIGN.md`](CONVERSION_DESIGN.md), [`docs/PHOTON_SPEC.md`](../docs/PHOTON_SPEC.md), [`docs/CHECKPOINT_SCHEMA.md`](../docs/CHECKPOINT_SCHEMA.md)  
**Implementation:** Pure Zig 0.17.1 + native Apple Metal (`src/conversion/{teacher,init,calibrate,cli,mod}.zig`, `tests/conversion_test.zig`; zero Python, PyTorch, JS, or shell scripts).

> **EPISTEMIC & PROVENANCE STATEMENT**
> - **Clean-Room & Licensing:** Uses exclusively Apache-2.0 `HuggingFaceTB/SmolLM2-135M` (pinned commit `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`) and permissive WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`, CC-BY-SA-3.0) fetched via the Hugging Face Datasets Server JSON API. Zero unofficial PHOTON repositories (V1–V4) or Mote were inspected or used.
> - **Independent Research Protocol:** This conversion recipe is an independent Refract experiment; no claim is made to reproduce Fujitsu's unpublished Kozuchi PHOTON conversion method.
> - **Honest Reporting:** Every metric, SHA-256 digest, Metal memory measurement, and verbatim BPE completion below comes directly from live Apple M5 Max execution. Remaining quality gaps vs. the dense teacher under our ~7-minute CPU calibration budget are reported verbatim without moving goalposts.

---

## 1. Environment, Provenance & Reproducible Commands

- **Hardware:** Apple M5 Max (18 CPU cores, 40-core GPU `MTLGPUFamilyApple10`, 128 GiB unified memory)
- **Toolchain:** Zig `0.17.1`, macOS `26.0+` arm64 target, MSL `4.0` (`refract 0.1.0-prototype`)
- **Teacher Source Files** (stored in gitignored `/Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-135M/`):
  - `config.json` — SHA-256: `1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843`
  - `tokenizer.json` — SHA-256: `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` (`49,152` vocab, `48,900` BPE merges)
  - `model.safetensors` — SHA-256: `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` (`BF16 -> FP32`, `134,515,008` params)
- **Corpus Splits** (stored in gitignored `/Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2/`):
  - Train split (`train_0000.json .. train_0900.json`, 1,000 rows): `65,374` BPE tokens (`512` packed windows × `64` tokens = `32,768` unique training tokens cached for top-64 teacher distillation).
  - Held-out Validation split (`val_0000.json .. val_0200.json`, 300 rows): `22,464` BPE tokens (`32` non-overlapping held-out windows × `64` tokens = `2,016` next-token evaluation targets).

### Exact Reproduction Commands

```sh
# 1. Run end-to-end pure-Zig conversion & staged distillation pipeline (ReleaseFast, 16 CPU threads)
zig build convert -Doptimize=ReleaseFast -- \
  --hf-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-135M \
  --corpus-dir /Users/sebastian/Developer/refract/zig-out/hf-cache/wikitext2 \
  --out-dir /Users/sebastian/Developer/refract/zig-out/models \
  --seq-len 64 --batch 8 --train-windows 512 --eval-windows 32 \
  --arm-b-steps 140 --arm-c-steps 120 --adapter-lr 0.003 --arm-c-lr 0.001 \
  --alpha 0.25 --gen-tokens 32 --drift-tokens 32 --threads 16 --seed 42

# 2. Standalone RFRT v1 inspection, CPU-vs-Metal parity, and Metal RecGen / HierGen benchmarks
zig build -Doptimize=ReleaseFast
./zig-out/bin/refract inspect --model /Users/sebastian/Developer/refract/zig-out/models/smolphoton-l2-u7-arm-c.rfrt
./zig-out/bin/refract parity \
  --model /Users/sebastian/Developer/refract/zig-out/models/smolphoton-l2-u7-arm-c.rfrt \
  --tokenizer /Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-135M/tokenizer.json \
  --prompt "The history of science " --mode recgen --max-tokens 16 --release-lower-encoders
./zig-out/bin/refract generate \
  --model /Users/sebastian/Developer/refract/zig-out/models/smolphoton-l2-u7-arm-c.rfrt \
  --tokenizer /Users/sebastian/Developer/refract/zig-out/hf-cache/SmolLM2-135M/tokenizer.json \
  --prompt "The history of science " --mode recgen --backend metal --max-tokens 48 --release-lower-encoders --stats
```

---

## 2. Architecture & Parameter Accounting (`SmolPHOTON-L2-U7`)

- **Dense Teacher (`SmolLM2-135M`):** `30` layers, `D = 576`, `d_ff = 1,536`, `9/3` GQA (`head_dim = 64`), `V = 49,152`, `rope_theta = 100000.0`, `rms_norm_eps = 1e-5`, tied `embed_tokens`/`lm_head`, exact **`134,515,008`** parameters.
- **Target PHOTON (`SmolPHOTON-L2-U7`):** `L = 2`, `C = [4, 4]` (`B = 16`), `R = [2, 2]`, `D_0_enc = 144`, `D = 576`, `d_ff = 1,536`, `9/3` GQA (`head_dim = 64`), `n_layers = 7` per stack (`28` layers total: `enc[1] = 0..6`, `enc[2] = 7..13`, drops middle `14..15`, `dec[2] = 16..22`, `dec[1] = 23..29`), `chunker[1] = concat`, `chunker[2] = rmsnorm_linear`, `start_latent = learned`, untied `enc_embed`/`dec_embed`/`lm_head`, exact **`165,485,952`** parameters (`267` canonical tensors, `661,963,488` bytes FP32 `RFRT` v1).
- **Initialization:** Truncated SVD/PCA projection of centered teacher `embed_tokens` (`576 -> 144`, RMS-matched to teacher embeddings) for `enc_embed`; mean-pool linear init for `chunker[2]`; near-identity split init for `conv[1..2]`; empirical mean hidden state of teacher layer `13` for `start_latent` (strictly non-zero per `PHOTON_SPEC.md` §3.5); exact clones of teacher layers, `model.norm -> dec[1].final_norm`, and `embed_tokens -> dec_embed, lm_head`.
- **Trainable Budgets:**
  - **Arm B (Frozen-Backbone Adapters Only):** **`9,740,160`** params (`5.89%` of student: `enc_embed`, `chunker[2]`, `conv[1..2]`, `start_latent`, and 4 stack `final_norm`s; all 28 pretrained Transformer layers + `dec_embed` + `lm_head` strictly frozen with verified **`frozen_max_delta = 0.00e0`**).
  - **Arm C (Selective Unfreeze):** **`45,141,120`** params (`27.28%` of student: all `9.74M` adapters + 10 interface Transformer layers — `dec[1]` layers `{0, 4, 5, 6}`, `dec[2]` layers `{0, 6}`, `enc[2]` layers `{0, 6}`, `enc[1]` layers `{0, 6}` — with 10× differential LR `1e-3` adapters / `1e-4` backbone; `dec_embed` and `lm_head` remain frozen).
  - **RecGen Lower-Encoder Releasable Group (`enc_embed` + `enc[1]`):** **`31,859,136`** params (`65` tensors, `127,436,544` logical FP32 bytes), leaving `133,626,816` resident decode params (fewer than the `134.52M`-param dense teacher).

---

## 3. Experimental Results: Arm 0 vs. Arm A vs. Arm B vs. Arm C

All arms are evaluated on the **exact same 32 held-out WikiText-2 validation windows (`2,016` next-token targets)** with strictly token-only NLL and `PPL = exp(token_nll)` (never contaminated by `alpha * L_rec`). Rollout drift measures 32 greedy steps on `"The history of science "`. Total conversion pipeline wall-clock on 16 CPU threads: **`423.13 s`** (`7m 03s`, including `36.32 s` teacher top-64 target precomputation).

| Arm / Checkpoint | Total Params | Trainable Params | Train Steps (Tokens) | Wall-Clock | Held-Out `val_nll` | Held-Out `val_ppl` | Held-Out `val_lrec` | `HierGen` vs `RecGen` Mean KL | Max Logit Diff | Rollout Cos Dist | Token Agree (32 tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 0 (Teacher `SmolLM2-135M`)** | `134,515,008` | `0` | — | `4.38 s` (eval) | **`3.4861`** | **`32.658`** | — | — | — | — | — |
| **Arm A (Zero-Init Control)** | `165,485,952` | `0` | `0` (`0`) | `7.44 s` | `14.2359` | `1,522,554.139` | `0.8873` | `10.5573` | `39.9970` | `0.5805` | `9.4%` |
| **Arm B (Frozen-Backbone Adapters, $\alpha=0.25$)** | `165,485,952` | `9,740,160` | `140` (`70,560`) | `104.79 s` | `8.7494` | `6,306.663` | `0.4233` | **`0.8245`** | **`20.6993`** | **`0.0495`** | **`59.4%`** |
| **Arm C (Selective Unfreeze, $\alpha=0.00$)** | `165,485,952` | `45,141,120` | `+120` (`+60,480`) | `121.29 s` | **`8.2878`** | **`3,974.907`** | `0.4903` | `3.2036` | `25.8461` | `0.1894` | `25.0%` |
| **Arm C (Selective Unfreeze, $\alpha=0.25$)** | `165,485,952` | `45,141,120` | `+120` (`+60,480`) | `122.16 s` | `8.2976` | `4,014.054` | **`0.3442`** | `3.0515` | `27.8438` | `0.0900` | `28.1%` |
| *Arm C ($\alpha=0.25$, Formal Meta-HierGen vs RecGen)* | — | — | — | — | — | — | — | `1.2847` | `25.3564` | **`0.0178`** | **`65.6%`** |

### Exported `RFRT` v1 Checkpoints (All Verified `is_synthetic_fixture = false`)

| Checkpoint File (`/Users/sebastian/Developer/refract/zig-out/models/`) | Size (Bytes) | Params | Verified SHA-256 |
|---|---:|---:|---|
| `smolphoton-l2-u7-zero-init.rfrt` | `661,963,488` | `165,485,952` | `92a9c9d1b3278f2a94e57386abfefdc9a89be451f01ea65d4023595e4fa2940f` |
| `smolphoton-l2-u7-arm-b.rfrt` | `661,963,488` | `165,485,952` | `7da0d5bfb057d5947de3a40ca6bc441ef04c9b5604fae8712d944846fcc82658` |
| `smolphoton-l2-u7-arm-c-alpha0.rfrt` | `661,963,488` | `165,485,952` | `0e1aa07388381bc97754f978176bfd38e3b3f7fd47f526a1e6bd31c8fef955ad` |
| `smolphoton-l2-u7-arm-c.rfrt` | `661,963,488` | `165,485,952` | `f65fb1102df1d311c29c1ddfe0757c9438ab792ccd6e06348c078e0c01e96077` |

### Verbatim BPE-Decoded Greedy Completions (32 New Tokens)

- **Arm 0 (Teacher `SmolLM2-135M`)**
  - Prompt 1 (`"The history of science "`): `"The history of science 101\n\nThe history of science 101\n\nThe history of science 101\n\nThe history of science 10"` *(trailing space triggers standalone `Ġ` token in BPE)*
  - Prompt 2 (`"The history of science is"`): `"The history of science is a history of the search for truth. It is a history of the search for truth in the search for truth. It is a history of the search for truth"` *(coherent English prose confirming exact teacher weight, half-split RoPE, and BPE alignment)*
- **Arm A (Zero-Init Control)**
  - `HierGen`: `"The history of science ucoseaughed."\xd0\xb3 SegidencesMetaInfo Assamalore dictirty::::pliance\xbd\x99\xb6cientious):**):**aughteredlesndden D3spum\xc2\xa0\x81uma"`
  - `RecGen` : `"The history of science ucoseaughed."agineurred\x82ousiban\xd0\xb0rvelually\x89wisewise withoutwanaaleighwana I I I Iasionally dueove missamma\n function dirrottle"`
- **Arm B (Frozen-Backbone Adapters, 140 steps)**
  - `HierGen`: `"The history of science 111 111 111 111 the 11 100 100 111 "`
  - `RecGen` : `"The history of science 111 the 11 the 11 111 the 11 the 11 the 11 111 the"`
- **Arm C (Selective Unfreeze, $\alpha = 0.00$, +120 steps)**
  - `HierGen`: `"The history of science 199 19919991999 1991999 1991999 ."`
  - `RecGen` : `"The history of science 199\n\n\n\n the 19 199 the game,  the game,  the 11 199 the"`
- **Arm C (Selective Unfreeze, $\alpha = 0.25$, +120 steps)**
  - `HierGen` (Prompt 1): `"The history of science 199 19919991999 1991999 1981999 "`
  - `RecGen`  (Prompt 1): `"The history of science 199\n\n\n\n 199 199 the game,  the game,  the New 1 199 the"`
  - `HierGen` (Prompt 2): `"The history of science is the 1199919001999 1991999 1991999 "`
  - `RecGen`  (Prompt 2): `"The history of science is the 1\n\n\n\n 199 199 the game,  the game,  the New 1 199 the"`

---

## 4. Live Apple M5 Max Standalone Metal CLI Verification (C3-EVAL)

All three standalone `./zig-out/bin/refract` commands executed cleanly directly against the real 165.5M-parameter `smolphoton-l2-u7-arm-c.rfrt` (`is_synthetic_fixture = false`) and `SmolLM2-135M/tokenizer.json` on Apple M5 Max Metal:

### 4.1 `refract inspect`

- **Status:** `VALID` (`RFRT v1`, `photon-hierarchical`, `photon-spec-g0`, `is_synthetic_fixture = false`)
- **Geometry:** `267` tensors, **`165,485,952`** parameters, `file_bytes = 661,963,488`, `total_tensor_bytes = 661,943,808`
- **Residency Groups:** `lower_encoder_group_bytes = 127,436,544` (`65` tensors = `31,859,136` params), `core_decode_group_bytes = 534,507,264` (`202` tensors = `133,626,816` params)

### 4.2 `refract parity` (`--mode recgen --max-tokens 16 --release-lower-encoders`)

- **Result:** **`PASS`** on `Apple M5 Max`
- **Numerical Parity:** `overall = 8.106e-5` (`prefill = 6.104e-5`, `decode = 8.106e-5`, within strict FP32 tolerance `1.0e-4`)
- **Token & Counter Identity:** `cpu = 16`, `metal = 16` (`match = true`, `stop_match = true`, `counters_match = true`)
- **RecGen Enforcement:** `lower_encoder_decode_dispatches = 0`
- **Physical GPU Memory Release:** `metal_alloc_freed = 149,480,448 B` (`142.56 MiB`); live Metal driver `[MTLDevice currentAllocatedSize]` dropped **`690,733,056 -> 541,261,824 B`** (`-149,471,232 B` = **`-142.55 MiB`**)

### 4.3 `refract generate` (`--backend metal --max-tokens 48 --stats`)

| Metric | `RecGen` (`--release-lower-encoders`) | `HierGen` (Retained Lower Encoders) | Delta / Observation |
|---|---:|---:|---|
| **Decode Throughput (FP32, M5 Max)** | **`346.1 tok/s`** | `348.9 tok/s` | Real 165.5M-param FP32 Metal decode |
| **TTFT / Total Wall-Clock (48 tok)** | `10.777 ms` / `149.449 ms` | `13.161 ms` / `150.725 ms` | 1 prefill CB + 48 decode CBs (`1 CB/step`) |
| **GPU Active Time (`metal_gpu_ms`)** | `124.126 ms` (`7,613` dispatches) | `128.455 ms` (`8,986` dispatches) | `-1,373` GPU dispatches in RecGen |
| **`lower_encoder_decode_dispatches`** | **`0`** (`enc_decode[0] = 0`) | `1,380` (`enc_decode[0] = 12`) | Strict zero lower-encoder compute in RecGen |
| **Allocated Encoder KV Cache** | **`5,505,024 B`** (`5.25 MiB`, `lower = 0`) | `27,525,120 B` (`26.25 MiB`) | **5.00× lower allocated encoder KV** |
| **Resident Metal Weight Bytes** | **`534,511,616 B`** (`509.75 MiB`) | `661,962,752 B` (`631.30 MiB`) | **`-127,451,136 B` (`-121.55 MiB`)** lower encoder weights freed |
| **Tracked Device Allocated Bytes** | **`540,566,528 B`** (`live_buffers = 9`) | `690,037,760 B` (`live_buffers = 11`) | **`-149,480,448 B` (`-142.56 MiB`)** total freed |
| **Live `[MTLDevice currentAllocatedSize]`** | **`541,261,824 B`** (`516.19 MiB`) | `690,733,056 B` (`658.73 MiB`) | **`-149,471,232 B` (`-142.55 MiB`)** verified driver drop |

---

## 5. Honest Assessment Against Falsification Gates & Stage-2 Scale-Up Recommendations

Evaluating strictly against the frozen gates in [`research/CONVERSION_DESIGN.md`](CONVERSION_DESIGN.md) §4.2:

1. **Anti-Spoofing Sanity (Arm A): PASS.** Arm A yields `val_nll = 14.2359` (`ΔNLL = +10.75 >> +1.0`, `val_ppl = 1.52M` vs. teacher `32.66`) and incoherent token soup, proving mechanical weight partitioning alone is not conversion.
2. **Frozen-Backbone Adapter Calibration (Arm B): MECHANICS VERIFIED.** Updating strictly the `9,740,160` adapter parameters (`frozen_max_delta = 0.00e0` across all 28 Transformer layers, `dec_embed`, and `lm_head`) reduced held-out `val_nll` by `5.49` nats (`14.24 -> 8.75`, **241× lower PPL**), cut `val_lrec` in half (`0.887 -> 0.423`), reduced eager `HierGen`-vs-`RecGen` KL by **12.8×** (`10.56 -> 0.82`), and increased 32-token agreement from `9.4%` to `59.4%` in just `104.8 s`.
3. **Recursive Consistency Regularization ($\alpha = 0.25$ vs. $\alpha = 0.00$, H4): DIRECTIONALLY SUPPORTED, NOT YET CONVERGED.** During Arm C selective unfreezing, setting $\alpha = 0.00$ caused `val_lrec` to regress (`0.4233 -> 0.4903`) and rollout bottleneck cosine distance to jump `3.8×` (`0.0495 -> 0.1894`). Retaining $\alpha = 0.25$ (`stop_grad_target = true`) reduced `val_lrec` by **30% relative to $\alpha = 0.00$** (`0.4903 -> 0.3442`) and halved rollout cosine distance (`0.1894 -> 0.0900`; `0.0178` under formal meta-HierGen) for only `+0.0098` NLL (`8.2878 -> 8.2976`). However, `val_lrec = 0.3442` remains above the final `< 0.15` target, and unfreezing 10 layers on a small 32.8K-token slice increased eager rollout KL (`0.82 -> 3.05`) relative to Arm B as `dec[1]` sharpened its sensitivity to latent drift.
4. **Absolute Quality Recovery (Arm C vs. Arm 0): FAIL / NOT YET MET AT THIS COMPUTE BUDGET.** At `131,040` total training tokens (`~7 min` pure-Zig CPU calibration, `< 0.03%` of the `500M`-token Stage-2 budget planned in `CONVERSION_DESIGN.md` §3.2), Arm C reaches `val_nll = 8.2976` (`val_ppl = 4,014.05`, **`122.9×` teacher PPL `32.66`**) and outputs repetitive Wikipedia-biased fragments (`"199 ... the game, ..."` reflecting the WikiText-2 train slice's opening *Valkyria Chronicles III* articles) rather than fluent open-domain English. **Do not claim full dense-to-PHOTON quality recovery from this Stage-1 budget; H6 (MoE conversion) remains gated.**
5. **Runtime Verification (C3-EVAL): PASS.** Real 165.5M-param `smolphoton-l2-u7-arm-c.rfrt` passes strict `RFRT` v1 inspection, passes CPU-vs-Metal `RecGen` numerical parity (`8.106e-5 <= 1e-4`), runs at **`346.1 tok/s`** FP32 on Apple M5 Max Metal with **`0`** lower-encoder decode dispatches, and physically releases **`149.48 MB` (`142.56 MiB`)** of GPU memory (`690.73 -> 541.26 MB` live driver bytes).

### Concrete Recommendations for Stage-2 Scale-Up

1. **Metal-Accelerated Backward Trainer:** Our pure-Zig 16-core CPU trainer achieves ~`640–800 tok/s` (`~1.0 s/step` at `batch=8, T=64`) on 165.5M params. Moving forward+backward matmuls to Apple M5 Max's 40-core Metal GPU (including Metal 4 NAX BF16/FP16 GEMM) would yield an estimated `20–40×` training throughput increase (`~15–25K tok/s`), making a `50M–200M` token Stage-2 run feasible in `1–3 hours`.
2. **Diverse Streaming Corpus (`FineWeb-Edu`):** Replace the `32.8K`-token WikiText-2 slice (which caused visible repetition of `"199"` and `"the game"` after ~2–4 epochs) with `50M–500M` unique streaming tokens from `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-By) at `T = 512..2048`.
3. **Full Unfreeze + Higher $\alpha$ Schedule in Stage 2:** After 10M-token Arm B adapter warmup, unfreeze all 28 Transformer layers + `dec_embed`/`lm_head` with differential LR (`1e-3` adapters, `1e-4` backbone), sweep $\alpha \in \{0.25, 0.5, 1.0\}$ with `stop_grad_target = true` to drive `val_lrec < 0.15`, and add the matched-FLOP Arm D scratch-PHOTON control (`CONVERSION_DESIGN.md` §3.1).
4. **INT8 NAX Deployment:** Combine the Stage-2 converted `SmolPHOTON-L2-U7` checkpoint with Refract's `G6-INT8-RUNTIME` (`refract generate --quant i8 --mode recgen --release-lower-encoders`) to compress resident decode weights from `509.75 MiB` (FP32) down to `~130 MiB` (INT8) on Apple M5 Max.
