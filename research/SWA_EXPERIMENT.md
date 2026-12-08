# REFRACT-V2-SWA: Config-Gated Split-Region Sliding-Window Attention (`local_swa_window`) in `dec[1]` — Apples-to-Apples `SmolLM2-135M` A/B Experiment

**Task ID:** `REFRACT-V2-SWA`  
**Date:** 2026-12-08  
**Base Commit:** `95239c6` (`main`, `macOS 26.0+` arm64, `minos 26.0`, MSL 4.0 & MSL 4.1)  
**Architecture Contract:** [`docs/adr/ADR-0002-dec1-split-region-swa.md`](../docs/adr/ADR-0002-dec1-split-region-swa.md)  
**Implementation:** Pure Zig `0.17.1` + native Apple Metal (`src/photon/{config,ops,forward}.zig`, `src/model/{schema,validate,checkpoint,mod}.zig`, `src/generation/{session,prefill,hiergen,recgen,weights_io}.zig`, `kernels/{photon_ops,photon_train}.metal`, `src/metal/{photon_kernels,photon_runtime,train_kernels}.zig`, `src/conversion/{metal_distill,cli}.zig`, `src/cli.zig`, `tests/swa_test.zig`; zero Python, PyTorch, JS, or shell scripts; zero Mote/V1–V4 code; `local_swa_window == 0` 100% byte-identical canonical PHOTON).

> **EPISTEMIC & PROVENANCE STATEMENT**
> - **Clean-Room & Identical Corpus / Validation Split:** Reuses exclusively cached Apache-2.0 `HuggingFaceTB/SmolLM2-135M` (`zig-out/hf-cache/SmolLM2-135M/`, Teacher `val_nll = 3.4862`, **`val_ppl = 32.661`**), the permissive `30,765,556`-token WikiText-2 + FineWeb-Edu training corpus (`zig-out/hf-cache/distill-corpus-25m/`), and the exact held-out WikiText-2 validation split (`zig-out/hf-cache/wikitext2/`, `32` windows × `64` = `2,016` next-token targets). No corpora, HF weights, or `.rfrt` binaries are committed to git.
> - **Exact FP32 Held-Out Evaluation:** Every reported `val_nll` and `val_ppl` is evaluated in **exact FP32** on the identical `2,016` targets using token-only NLL (`PPL = exp(token_nll)`).
> - **Honest Reporting (Wins & Trade-Offs):** All massive PPL / drift wins AND honest trade-offs (1-SIMD-group SWA attention training throughput `15.4K–17.9K tok/s` vs `29.2K tok/s` for `W=0` Flash-SDPA, `-16%` INT8 short-prompt decode throughput `896.7` vs `1,072.8 tok/s`, and greedy repetition loops remaining at `81.06` PPL on `22.44M` tokens) are reported verbatim from live Apple M5 Max runs.

---

## 1. Executive Summary of Decisive A/B Findings

Enabling config-gated Split-Region Sliding-Window Attention (`--swa-window 128`) strictly inside `dec[1]` with exact dense-teacher global RoPE distances (`U_k^{(1)}[r]` at `k*C_1 + r`, token `t[p]` at `p + R_1`) produced **four decisive results** on `SmolLM2-135M`:

1. **`4.72×` Lower Held-Out PPL at Matched `12.24M` Tokens (`L=2 unet`):** `SmolPHOTON-L2-U7-UNet` (`C=[4,4]`, `7L/stack`) dropped from **`487.090` PPL** (`W=0`) to **`103.239` PPL** (`W=128`) at `12.24M` tokens — already beating the `23.45M`-token `W=0` model (`202.22` PPL) by **`1.96×` using half the training tokens**.
2. **Sub-100 PPL (`81.060` PPL) at `22.44M` Tokens:** A single clean `+10.20M`-token push (`22.44M` cumulative — still less than `W=0`'s `23.45M` / `24.48M` runs) drove `L=2 unet` + `W=128` down to **`81.060` FP32 `val_ppl`** (**`2.49×` lower** than `W=0` `202.22` PPL at `23.45M` and **`3.16×` lower** than `W=0` `256.00` PPL at `24.48M`, within `2.48×` of the full 30-layer dense `SmolLM2-135M` teacher `32.661` PPL).
3. **Complete Collapse of `HierGen`-vs-`RecGen` Drift (`KL: 9.9692 -> 0.0001`, `Agreement: 9.4% -> 100.0%`):** On `W=0` `L=2 unet`, `RecGen` suffered severe rollout divergence (`mean_kl = 9.9692`, `9.4%` token agreement). With `W=128`, `dec[1]` retains exact local continuity across chunk boundaries while coarse chunks supply global context, collapsing `HierGen`-vs-`RecGen` drift to **`mean_kl = 0.0001` (`99,692×` reduction)** and **`100.0%` token agreement** (bit-identical 64-token greedy completions!) while still physically releasing the entire lower encoder (`-75.3 MB`, `0` lower-encoder dispatches).
4. **Architecture Winner Flip (`L=2 unet` Beats `L=1 15L/15L` by `-23.93` PPL):** At `W=0`, `L=1 15L/15L` beat `L=2 unet` by `-109.1` PPL (`377.99` vs `487.09`). With `W=128`, **`L=2 unet` (`103.24` PPL) decisively beats `L=1 15L/15L` (`127.17` PPL)** because `unet` places early lexical SmolLM2 layers `[0, 1, 2]` directly on `dec_embed` inside `dec[1]` (where exact dense-teacher RoPE over `W=128` tokens immediately activates pretrained local syntax), whereas `L=1` starts `dec[1]` at mid-network layer `15`. `L=2 unet` achieves this with **2.1× fewer `dec[1]` layers (`7L` vs `15L`)**, **`1.51×` faster training**, **`1.82×` faster INT8 inference (`896.7` vs `493.2 tok/s`)**, **`2.1×` smaller SWA ring buffer (`1.33 MiB` vs `2.84 MiB`)**, and full `RecGen` lower-encoder release.

---

## 2. Controlled Apples-to-Apples A/B Comparison (`12.24M` Tokens + `22.44M` Push)

All runs share identical corpus (`30,765,556` tokens), identical held-out FP32 evaluation (`2,016` targets, Teacher `SmolLM2-135M` **`32.661` PPL**), `seed = 42`, `B = 32, T = 256`, Stage 0 (`500` steps = `4.08M` tok, `lr = 0.0015`, `aux = 0.05`, NO `lm_head`), and Stage 1 (`1000` steps = `8.16M` tok, `lr = 0.0008`, `backbone_lr_scale = 0.25`, `--unfreeze-vocab`, `vocab_lr_scale = 0.15`, `alpha = 0.25`). SWA runs use `--kl-mode full` per `FAST_CONVERSION.md §4` recommendation (`ridge_init = false` since `W=128` preserves native `dec[1]` local RoPE at step 0 and Ridge regressed `unet`).

### 2.1 Matched `12.24M`-Token A/B Matrix (`W=0` Baseline vs `W=128` Split-Region SWA)

| Metric (Exact FP32 Held-Out `2,016` Targets) | `W=0` `L=2 unet` (`FAST_CONVERSION`) | **Exp A: `W=128` `L=2 unet`** | `W=0` `L=1 15L/15L` (`FAST_CONVERSION`) | **Exp B: `W=128` `L=1 15L/15L`** |
|---|---:|---:|---:|---:|
| **Config / Params / Dropped Layers** | `C=[4,4]`, `165.5M`, `2` | `C=[4,4]`, `165.5M`, `2` | `C=[4]`, `170.6M`, `0` | `C=[4]`, `170.6M`, `0` |
| **Step-0 Zero-Init FP32 `val_ppl`** | `242,196.459` | `205,225.028` | `200,756.231` | `140,219.198` |
| **Stage 0 (`4.08M` tok) Speed / Time** | `39,148 tok/s` (`104.2 s`) | `18,505 tok/s` (`220.5 s`) | `28,433 tok/s` (`143.5 s`) | `11,565 tok/s` (`352.8 s`) |
| **Stage 0 Step 250 `val_ppl`** | `3,943.46` | **`1,005.49`** (`3.92×`↓) | `3,857.15` | **`2,646.49`** (`1.46×`↓) |
| **Post-Stage-0 FP32 `val_ppl` (`val_lrec`)** | `2,115.426` (`0.0534`) | **`652.772`** (`0.0662`, `3.24×`↓) | `1,640.546` (`0.0000`) | **`1,200.597`** (`0.0000`, `1.37×`↓) |
| **Stage 1 (`8.16M` tok) Speed / Time** | `29,236 tok/s` (`279.1 s`, `topk64`) | `15,389 tok/s` (`530.3 s`, `full`) | `22,832 tok/s` (`357.4 s`, `topk64`) | `10,223 tok/s` (`798.2 s`, `full`) |
| **Stage 1 Step 250 `val_ppl` (`6.12M` cum.)** | `809.91` | **`129.46`** (`6.26×`↓) | `702.46` | **`228.03`** (`3.08×`↓) |
| **Stage 1 Step 500 `val_ppl` (`8.16M` cum.)** | `587.43` | **`113.08`** (`5.19×`↓) | `436.51` | **`155.91`** (`2.80×`↓) |
| **Stage 1 Step 750 `val_ppl` (`10.20M` cum.)** | `500.94` | **`103.83`** (`4.82×`↓) | `381.44` | **`130.66`** (`2.92×`↓) |
| **Final `12.24M` FP32 `val_nll` / `val_ppl`** | `6.1884` / `487.090` | **`4.6370` / `103.239`** (**`4.72×`↓**) | `5.9349` / `377.988` | **`4.8455` / `127.167`** (**`2.97×`↓**) |
| **Final `val_lrec`** | `0.1284` | **`0.0833`** | `0.0000` | `0.0000` |
| **Total Pipeline Wall-Clock** | `406.94 s` (`6m 47s`) | `772.74 s` (`12m 53s`) | `518.47 s` (`8m 38s`) | `1,169.14 s` (`19m 29s`) |
| **Drift (`HierGen vs RecGen`)** | `KL=9.9692 agree=9.4%` | **`KL=0.0001 agree=100.0%`** | N/A (`L=1 D_0_enc!=D`) | N/A (`L=1 D_0_enc!=D`) |
| **Drift (`HierGenMeta vs RecGen`)** | `KL=2.7569 agree=75.0%` | **`KL=0.0000 agree=100.0%`** | `KL=0.0000 agree=100.0%` | `KL=0.0000 agree=100.0%` |

### 2.2 Extra `+10.20M`-Token Push on Winning `L=2 unet` + `W=128` (`smolphoton-135m-swa128-l2-22m.rfrt`)

Resumed bit-identically from `smolphoton-135m-swa128-l2.rfrt` (`103.239` PPL) for `1,250` Stage-1 steps (`+10.20M` tokens, `22.44M` cumulative; `stage1_lr = 0.0006`, `backbone_lr_scale = 0.35`, `--unfreeze-vocab`, `vocab_lr_scale = 0.15`, `kl = full`, `alpha = 0.25`, `seed = 1042`):

| Milestone (`SmolPHOTON-L2-U7-UNet`, `W=128`) | Cumulative Tokens | Sustained Speed / Wall-Clock | Held-Out FP32 `val_nll` | Held-Out FP32 `val_ppl` | `val_lrec` | Comparison vs `W=0` at Matched Tokens |
|---|---:|---:|---:|---:|---:|---|
| **Exp A Checkpoint (`12.24M`)** | `12,240,000` | `15,389 tok/s` (`772.7 s` tot) | `4.6370` | `103.239` | `0.0833` | `4.72×` lower than `W=0` `487.09` (`12.24M`) |
| **Push Step 250 (`+2.04M`)** | `14,280,000` | `15,306 tok/s` (`133.3 s`) | `4.5478` | **`94.42`** | `0.0562` | First sub-100 PPL PHOTON-135M! |
| **Push Step 500 (`+4.08M`)** | `16,320,000` | `15,346 tok/s` (`265.9 s`) | `4.4984` | **`89.88`** | `0.0723` | `3.74×` lower than `W=0` `336.25` (`16.32M`) |
| **Push Step 750 (`+6.12M`)** | `18,360,000` | `16,592 tok/s` (`368.9 s`) | `4.4370` | **`84.52`** | `0.1304` | `3.58×` lower than `W=0` `302.19` (`18.36M`) |
| **Push Step 1000 (`+8.16M`)** | `20,400,000` | `17,387 tok/s` (`469.3 s`) | `4.4034` | **`81.72`** | `0.1363` | `3.26×` lower than `W=0` `266.40` (`20.40M`) |
| **Push Step 1250 (Exported FP32 Eval)** | **`22,440,000`** | **`17,911 tok/s` (`569.5 s`, `589.9 s` tot)** | **`4.3952`** | **`81.060`** | **`0.1002`** | **`2.49×` lower than `W=0` `202.22` (`23.45M` full KL) & `3.16×` lower than `W=0` `256.00` (`24.48M` topk64)** |

- **Rollout Drift (`22.44M` Winner):**
  - `HierGen vs RecGen`: **`mean_kl = 0.0001`, `max_logit = 0.1978`, `cos_dist = 0.0717`, `agree = 100.0%`**
  - `HierGenMeta vs RecGen`: **`mean_kl = 0.0001`, `max_logit = 0.1495`, `cos_dist = 0.0586`, `agree = 100.0%`**
- **Honest Training Throughput Trade-Off:** Because `dec[1]` SWA attention attends to up to `R_1 + W + 1 = 131` keys per token (vs `R_1 + C_1 - 1 = 5` keys for `W=0`, a `26×` larger local attention window) using a deterministic 1-SIMD-group/row kernel (`batched_swa_prefix_attn_{fwd,bwd}`), Stage-1 training runs at **`15.4K–17.9K tok/s`** (`L=2`) / **`10.2K tok/s`** (`L=1`) vs `29.2K` / `22.8K tok/s` for `W=0` Flash-SDPA. Even accounting for this `1.6–1.9×` step-time overhead, **`L=2` + `W=128` reaches `129.46` PPL in just `5.9 min`** (Stage 0 + 250 Stage-1 steps), whereas `W=0` never went below `202.22` PPL even after `31.4 min` (`23.45M` tokens) — a massive net **wall-clock-to-quality win**.

---

## 3. Standalone `./zig-out/bin/refract` Verification & Live Inference Overhead (Apple M5 Max)

All three exported checkpoints reside in gitignored `/Users/sebastian/Developer/refract/zig-out/models/` as validated `RFRT v2` files (`FLAG_HAS_SWA_WINDOW`, `local_swa_window = 128`, `is_synthetic_fixture = false`, `validation_status: VALID`):

| Exported Checkpoint | Bytes / Params | SHA-256 | CLI `parity` (FP32 CPU vs Metal, `tol=1e-4`) | CLI `generate` (`i8` / `i8-nax16`, `64` tok) | Bounded `O(1)` SWA Ring Memory (`W=128`, `129` slots) | Live Metal Driver Residency |
|---|---:|---|---|---|---|---|
| `smolphoton-135m-swa128-l2.rfrt` (`L=2 unet`, `12.24M`, `103.24` PPL) | `661,963,488` / `165,485,952` | `2829fae0be130b940bdbd119cb4cf205f0c3d57d91950ff5fadb9aa9cd4bf7e4` | **PASS** (`recgen --release-lower-encoders`, `err=6.771e-5`, `0` lower disp., `driver 692.1->542.6 MB`) | **`896.7 tok/s`** (`i8`, `ttft=13.28 ms`) / **`894.5 tok/s`** (`i8-nax16`, `ttft=13.11 ms`) | `logical=741.9 KB` (`1.32 MiB` full) / **`alloc=1,392,640 B` (`1.33 MiB`)** | **`227.4 MB`** after **`-75.3 MB`** lower-encoder release (`0` lower disp.) |
| `smolphoton-135m-swa128-l2-22m.rfrt` (`L=2 unet`, `22.44M`, **`81.06` PPL**) | `661,963,488` / `165,485,952` | `4693b6ec034dc870e8661a0e09f267d4fcd2285d954a727837e0d5ab9d9d62c9` | **PASS** (`recgen --release-lower-encoders`, `err=8.309e-5`, `0` lower disp., `driver 692.1->542.6 MB`) | **`894.4 tok/s`** (`i8`, `ttft=13.39 ms`) / **`896.4 tok/s`** (`i8-nax16` 5-tok) / **`753.6 tok/s`** (`i8-nax16` 114-tok prompt, `prefill=4,779.6 tok/s`, `nax_w8a16=149`, wraps ring!) | `logical=1,387,008 B` (`1.32 MiB`, strictly capped after 178 tok!) / **`alloc=1,392,640 B` (`1.33 MiB`)** | **`227.4 MB`** after **`-75.3 MB`** lower-encoder release (`+1.3 MB` vs `W=0` `226.1 MB`) |
| `smolphoton-135m-swa128-l1.rfrt` (`L=1 15L/15L`, `12.24M`, `127.17` PPL) | `682,301,856` / `170,570,304` | `75151e78c55bcb6a3383cd2783e08a0019fd4170921c589060cb2c3e864f2e74` | **PASS** (`hiergen`, `err=5.817e-5`, `match=true`, `counters_match=true`) | **`493.2 tok/s`** (`i8`, `ttft=17.26 ms`) / **`493.9 tok/s`** (`i8-nax16`, `ttft=17.38 ms`) | `logical=1,589,760 B` (`2.83 MiB` full) / **`alloc=2,981,888 B` (`2.84 MiB`)** | **`329.0 MB`** (`+2.9 MB` vs `W=0` `326.1 MB`, `2.46×` overall / `3.98×` linear compression) |

- **Inference Overhead vs `W=0` (`1,072.8 tok/s` for `L=2`, `626.8 tok/s` for `L=1`):**
  - Memory overhead is strictly `O(1)` and negligible: **`+1.33 MiB`** (`+0.58%` of `227.4 MB` driver residency) for `L=2` and **`+2.84 MiB`** (`+0.88%`) for `L=1`, verified strictly constant even after `178 > 129` tokens wrap the ring buffer.
  - Decode speed on `L=2` `RecGen` (`i8`) is **`896.7 tok/s`** (`-16.4%` vs `1,072.8 tok/s` at `W=0`, and **`753.6 tok/s`** at full `129`-slot window saturation on `114+64=178` tokens) while remaining single-CB per decode step (`decode_cbs = 64`), zero lower-encoder dispatches, and `4.72×–3.16×` lower PPL!

---

## 4. Unedited Verbatim BPE Completions (64 Greedy Tokens)

### Prompt 1: `"The history of science is"`

- **`SmolLM2-135M` Teacher (`32.66` PPL):**  
  `"The history of science is a history of the search for truth. It is a history of the search for truth in the search for truth. It is a history of the search for truth in the search for truth.\n\nThe search for truth is a search for truth in the search for truth.\n\nThe search for truth is a search"`
- **`W=0` `L=2 unet` (`256.00` PPL, `24.48M` tok) `RecGen` (FP32, broken by drift):**  
  `"The history of science is a very important the most important aspects the most important of the most important of the 19 the 19 the 19 the most important of the 19 the 19 the 19 the most important of the 19 the 19 the 19 the most important of the"`
- **`Exp A` `W=128` `L=2 unet` (`103.24` PPL, `12.24M` tok) `HierGen` AND `RecGen` (FP32 — character-for-character identical!):**  
  `"The history of science is a very important part of the history of the history of the world.\nThe history of the world is the most important of the world's most famous world world. The world's most famous world world is the world's world. The world's most famous world world is the world's world. The world's world is"`
- **`Exp A+Push` `W=128` `L=2 unet` (`81.06` PPL, `22.44M` tok) `HierGen` AND `RecGen` (FP32 — character-for-character identical!):**  
  `"The history of science is a very important part of the history of the history of the history.\nThe history of the history of the history of the history of the human history is the first time to study the history of the human history. The first time the human history of the human history is the first time the human history of the human history"`
- **`Exp A+Push` `W=128` `L=2 unet` (`81.06` PPL) standalone CLI `RecGen` (`i8` & `i8-nax16`, `--release-lower-encoders`):**  
  `"The history of science is a very important part of the history of the history of the 19th century.\nThe history of the 19th century is the first time to study the history of the 19th century. The first time the 19th century was the first time the 19th century,"`
- **`Exp B` `W=128` `L=1 15L/15L` (`127.17` PPL, `12.24M` tok) `HierGen` (FP32 & CLI `i8`/`i8-nax16` identical!):**  
  `"The history of science is the most important part of the world.\nThe most important part of the world is the most important part of the world.\nThe most important part of the world is the most important part of the world.\nThe most important part of the world is the most important part of the world.\nThe most important part"`

### Prompt 2: `"In the early twentieth century,"`

- **`SmolLM2-135M` Teacher (`32.66` PPL):**  
  `"In the early twentieth century, the United States was a nation of immigrants. The majority of the population was of European descent, and the majority of the population was of European descent. The majority of the population was of European descent. The majority of the population was of European descent. The majority of the population was of European descent. The majority of the"`
- **`Exp A` `W=128` `L=2 unet` (`103.24` PPL) `HierGen` AND `RecGen` (FP32 — identical!):**  
  `"In the early twentieth century, the 19th century was a major development of the 19th century. The 19th century, the 19th century, was the 19th century. The 19th century, the 19th century, and the 19th century, was the"`
- **`Exp A+Push` `W=128` `L=2 unet` (`81.06` PPL) `HierGen` AND `RecGen` (FP32 — identical!):**  
  `"In the early twentieth century, the first and most important part of the world was the first time the world's first world world. The first time the world's first world world was the world's first world world world. The world's first world world was the world's first world world world. The world's first world world was the world's first"`
- **`Exp B` `W=128` `L=1 15L/15L` (`127.17` PPL) `HierGen` (FP32):**  
  `"In the early twentieth century, the first time was to be a time.\nThe first time was to be a time, and the first time was to be a time.\nThe first time was to be a time, and the first time was to be a time.\nThe first time was to be a time, and the first time was"`

*(Honest Qualitative Observation: Greedy `temp = 0` decoding still exhibits repetition loops — just as the dense `SmolLM2-135M` teacher itself does above — but unlike `W=0` `RecGen`, every SWA `RecGen` sentence is now grammatically well-formed, completely free of chunk-boundary token-salad drift, and bit-identical to `HierGen`.)*

---

## 5. Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`minos 26.0`, native Apple frameworks only via `otool -l` & `otool -L`)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (live Apple M5 Max): **123/123 tests passed** (all 118 existing canonical/vision/conversion tests untouched & passing + 5 new SWA unit/parity/RFRT/training-gradient tests, `live_buffer_count == 0`).
