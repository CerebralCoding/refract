# Refract-v2 Hillclimbing Ledger (`HILLCLIMB.md`)

**Living Benchmark Ledger:** Frozen Canonical ACL 2026 PHOTON (`W=0`) $\rightarrow$ Rung 1 (`dec[1]` Split-Region SWA `W=128`) $\rightarrow$ Rung 2 (`JEPA/EMA L_rec` + 1-Step `RecGen` Scheduled Rollout + `T=512` Long-Context Training + INT8 Global `KV`) $\rightarrow$ Rung 3 (`enc[2]` Looped Coarse Encoder `R=3` w/ LPT Recursion-1 Shared KV — Matched-Token A/B vs `R=1`)  
**Hardware:** Apple M5 Max (`Apple10`, `Metal 4`, `BF16-NAX`, Unified Memory, `macOS 26.0+` arm64, `minos 26.0`, MSL 4.0 & MSL 4.1)  
**Architecture Contracts:** [`docs/PHOTON_SPEC.md`](../docs/PHOTON_SPEC.md) (Frozen Canonical), [`docs/adr/ADR-0002-dec1-split-region-swa.md`](../docs/adr/ADR-0002-dec1-split-region-swa.md) (Rung 1), [`docs/adr/ADR-0003-jepa-lrec-and-int8-kv.md`](../docs/adr/ADR-0003-jepa-lrec-and-int8-kv.md) (Rung 2), [`docs/adr/ADR-0004-looped-coarse-encoder-lpt.md`](../docs/adr/ADR-0004-looped-coarse-encoder-lpt.md) (Rung 3)  
**Implementation:** Pure Zig `0.17.1` + native Apple Metal ONLY (zero Python, PyTorch, JS, or shell scripts; zero Mote/V1–V4 code; canonical `W=0, loops=1, kv_quant=f32, rec_loss_mode=cosine, rec_scheduled_p=0` 100% untouched).

> **EPISTEMIC & PROVENANCE STATEMENT**
> - **Identical Teacher, Corpus, and Held-Out Splits:** Every rung is distilled from Apache-2.0 `HuggingFaceTB/SmolLM2-135M` (`134.5M` params, `30L`) on the cached `30,765,556`-token WikiText-2 + FineWeb-Edu corpus (`zig-out/hf-cache/distill-corpus-25m/`) and evaluated in **exact FP32** on the identical held-out WikiText-2 validation split (`zig-out/hf-cache/wikitext2/`, `22,464` tokens):
>   - `val_ppl_64`: exact backward-compatible `32 × 64 = 2,016` next-token targets (Teacher: **`32.661` PPL**).
>   - `val_ppl_512`: long-context `43 × 512 = 21,973` next-token targets — strictly **`> 4 × W`** (`W = 128`) (Teacher: **`15.710` PPL**).
> - **No Binaries in Git:** All `.rfrt` checkpoints live exclusively in gitignored `zig-out/models/`.
> - **Ruthless Honesty:** Every positive win AND every negative/nuanced finding (including Rung 1's hidden 160-token long-horizon `RecGen` collapse, Rung 2's step-137 short-prompt greedy tie-break fork, and greedy repetition loops) is reported verbatim from live Apple M5 Max runs.

---

## 1. Master Hillclimbing Progression (`SmolPHOTON-135M`, `L=2 unet`, `C=[4,4]`, `R=[2,2]`, `165.5M` Params)

| Rung / Model | Checkpoint (`zig-out/models/`, SHA-256 prefix) | Cum. Distill Tokens (`seq_len`) | FP32 `val_ppl_64` (`2,016` tgt) | FP32 `val_ppl_512` (`21,973` tgt) | `val_ppl_512_no_coarse` (`conv[1]` ZEROED) | Coarse-Prefix Gain (`delta_nll` / `delta_ppl`) | `lrec_cos` / `lrec_jepa` (`T=512`) | `192`-tok `RecGen` Drift (`5`-tok prompt) | `192`-tok `RecGen` Drift (`160`-tok WikiText-2 prompt, `352` tok tot.) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Teacher (`SmolLM2-135M`, 30L dense)** | HF cache (`134.5M` params) | Pretrained | **`32.661`** (`3.4862`) | **`15.710`** (`2.7543`) | N/A | N/A | N/A | N/A | N/A |
| **Frozen Canonical (`W=0`)** | `smolphoton-135m-fast-l2.rfrt` (`1d646e3f`) | `24.48M` (`T=256`) | `256.004` (`5.5452`) | `165.908` (`5.1114`) | `7,220.107` (`8.8846`) | `+3.7732` / `+7,054.2` (`+4,252%`) | `0.2126` / `0.4117` | `KL=10.2113`, `agree=9.4%`, `first_div=3` | `KL=8.7541`, `agree=19.3%`, `first_div=4` |
| **Rung 1 (`SWA W=128`)** | `smolphoton-135m-swa128-l2-22m.rfrt` (`4693b6ec`) | `22.44M` (`T=256`) | `81.060` (`4.3952`) | `50.354` (`3.9191`) | `110.292` (`4.7031`) | **`+0.7841`** / **`+59.94`** (`+119.04%`) | `0.0641` / `0.1155` | `KL=0.0005`, `agree=100.0%`, `cos_d=0.5611` | **`KL=5.4447`, `agree=15.1%`, `first_div=27`** (EXPOSED COLLAPSE!) |
| **Rung 2 (`JEPA/EMA + p=0.30 + T=512 + INT8 KV`)** | `smolphoton-135m-rung2.rfrt` (`d3ffa55b`) | `34.70M` (`+12.26M` at `T=512`) | `71.600` (`4.2711`) | `43.025` (`3.7618`) | `91.417` (`4.5154`) | `+0.7537` / `+48.39` (`+112.47%`) | **`0.0457`** / **`0.0825`** | `KL=1.5134`, `agree=74.0%`, `cos_d=0.1024`, `first_div=137` | **`KL=0.0001`, `agree=100.0%`, `cos_d=0.0293`, `first_div=null`** |
| **Rung 3 Control (`R=1`, Active Champion)** | `smolphoton-135m-rung3-ctrl-r1.rfrt` (`21dcb68d`) | `40.83M` (`+6.13M` at `T=512`) | **`69.225`** (`4.2374`) | **`41.325`** (`3.7215`) | `87.571` (`4.4724`) | **`+0.7510`** / **`+46.25`** (`+111.90%`) | `0.0547` / `0.0991` | `KL=4.3886`, `agree=30.7%`, `cos_d=0.1509`, `first_div=33` | `KL=3.4465`, `agree=46.9%`, `cos_d=0.0606`, `first_div=89` |
| **Rung 3 Treatment (`R=3` Looped `enc[2]` + LPT Shared KV)** | `smolphoton-135m-rung3-loop-r3.rfrt` (`153224bc`) | `40.83M` (`+6.13M` at `T=512`) | `69.220` (`4.2373`) | `41.325` (`3.7215`) | `87.578` (`4.4725`) | `+0.7511` / `+46.25` (`+111.92%`) | `0.0550` / `0.0997` | `KL=4.3887`, `agree=30.7%`, `cos_d=0.1467`, `first_div=33` | `KL=6.1558`, `agree=13.5%`, `cos_d=0.0648`, `first_div=20` |

---

## 2. Key Scientific Findings (Positive & Negative)

### 2.1 Coarse-Prefix Audit (`T = 512 > 4 × W`): `enc[2] -> dec[2] -> conv[1]` Is NOT Freeloading!

A critical scientific risk after Rung 1 was whether `dec[1]` SWA (`W = 128`) was doing all the work while `enc[2] -> dec[2] -> conv[1]` collapsed into a dead branch. Zeroing `conv[1]` output (`U_k^{(1)} = 0`) on the exact same `43 × 512 = 21,973`-target held-out WikiText-2 windows falsifies the freeloading hypothesis cleanly:
- **Rung 1 (`W=128`):** Zeroing `conv[1]` degrades `val_ppl_512` from **`50.354` $\rightarrow$ `110.292`** (`+0.7841` nats, **`+119.04%` worse**).
- **Rung 2 (`W=128`, `T=512`, JEPA/EMA + `p=0.30`):** Zeroing `conv[1]` degrades `val_ppl_512` from **`43.025` $\rightarrow$ `91.417`** (`+0.7537` nats, **`+112.47%` worse**).
- Both local `dec[1]` SWA (`110.292 -> 91.417`) AND global `enc[2] -> dec[2] -> conv[1]` improved together under Rung 2, driving `val_ppl_512` down **`-14.6%`** (`50.354 -> 43.025`, `3.86×` better than Frozen Canonical `W=0` `165.908`) and `val_ppl_64` down **`-11.7%`** (`81.060 -> 71.600`, within `2.19×` of dense 30L `SmolLM2-135M`).

### 2.2 Long-Horizon `RecGen` Drift Audit (`192` Tokens Past `W = 128`): Hidden Rung 1 Collapse Fixed on Real Text

Testing `HierGen` vs `RecGen` strictly past `W = 128` uncovered an important blind spot in Rung 1's short-prompt evaluation:
- **Hidden Rung 1 Failure Exposed:** Although Rung 1 achieved `KL = 0.0001 / 100% agree` on short 5-token greedy prompts (`64` steps), extending to a real **`160`-token WikiText-2 validation prompt + `192` generated tokens (`352` total tokens, wrapping the `W=128` ring buffer `2.75×`)** caused Rung 1 `RecGen` to diverge catastrophically at step `27` (**`mean_kl = 5.4447`, `max_kl = 14.1171`, `max_logit = 40.2233`, `agree = 15.1%`**). Even on the 5-token prompt over `192` tokens, Rung 1's latent bottleneck cosine distance silently ballooned to **`0.5611`**.
- **Rung 2 Breakthrough on Real `160`-Token WikiText-2 Prompt:** Training at `T = 512` with norm-aware JEPA/EMA `L_rec` (`ema = 0.996`) + 1-step `RecGen` scheduled rollout (`p = 0.30`) cut `T=512` `lrec_cos` by **`-28.7%`** (`0.0641 -> 0.0457`), cut `lrec_jepa` by **`-28.6%`** (`0.1155 -> 0.0825`), and **completely eliminated `160 + 192 = 352`-token `RecGen` drift**: **`mean_kl = 0.0001` (`54,447×` reduction), `max_kl = 0.0005`, `max_logit = 0.2328`, `cos_dist = 0.0293` (`2.84×` lower), `agree = 100.0%` (`first_div = null`, 192/192 bit-identical greedy tokens!)**.
- **Honest Negative / Nuanced Finding (5-Token Prompt at Step 137):** On the short 5-token prompt (`"The history of science is"`) over `192` tokens, Rung 2 slashed latent bottleneck drift **`5.48×` (`cos_dist: 0.5611 -> 0.1024`)** and stayed bit-identical through step `136` (past `W = 128`), but hit a single greedy argmax tie-break flip at **`step 137`** (`agree = 74.0%`, `mean_kl = 1.5134` across steps `137..191` because once greedy forks, subsequent `dec[1]` SWA windows attend to different token sequences). Note that on `64`-token rollouts (`HierGen vs RecGen` AND `HierGenMeta vs RecGen`), Rung 2 remains `KL = 0.0001`, `100.0%` token agreement.

### 2.3 Rung 2 Training Curve (`+12.26M` Tokens at `T = 512`, `B = 16`, Full KL, BF16-NAX)

Resumed from `smolphoton-135m-swa128-l2-22m.rfrt` (`81.060` PPL) for `1,500` steps (`12,264,000` targets; `lr = 0.0005`, `backbone_lr_scale = 0.35`, `--unfreeze-vocab`, `vocab_lr_scale = 0.15`, `--kl-mode full`, `--rec-loss-mode jepa-smooth-l1`, `--rec-ema-decay 0.996`, `--rec-scheduled-p 0.30`, `--alpha 0.25`, `seed = 2042`):

| Step | Cumulative New Tokens | Train NLL / KL / `L_rec` (`jepa`) | Held-Out `val_ppl_64` | Sustained Speed | Elapsed |
|---:|---:|---|---:|---:|---:|
| `0` (Rung 1) | `0` | — | `81.060` (FP32) | — | `0.0 s` |
| `300` | `2,452,800` | `4.3420` / `0.5026` / `0.0630` | `81.97` | `18,369 tok/s` | `133.5 s` |
| `600` | `4,905,600` | `4.1291` / `0.5193` / `0.0594` | `76.33` | `18,373 tok/s` | `267.0 s` |
| `900` | `7,358,400` | `4.0600` / `0.5128` / `0.0574` | `75.03` | `18,379 tok/s` | `400.4 s` |
| `1200` | `9,811,200` | `4.2608` / `0.4886` / `0.0582` | `72.30` | `18,383 tok/s` | `533.7 s` |
| `1500` (Final FP32) | **`12,264,000`** | `3.9646` / `0.5256` / `0.0661` | **`71.600`** (`4.2711`) | **`18,385 tok/s`** | **`667.1 s`** (`11m 07s`) |

*(Note: Sustained BF16-NAX throughput at `T=512` with online dense teacher + exact full 49K KL + EMA lower encoder + 30% scheduled rollout reached **`18,385 tok/s`** — actually slightly faster than Rung 1's `15.4K–17.9K tok/s` at `T=256`, confirming negligible overhead from JEPA/EMA and 1-step scheduled rollout!)*

---

## 3. Standalone `./zig-out/bin/refract` Verification & Live INT8 Global `KV` A/B (Apple M5 Max)

Exported Rung 2 checkpoint:
- **Path:** `/Users/sebastian/Developer/refract/zig-out/models/smolphoton-135m-rung2.rfrt` (`RFRT v2`, `661,963,488 B`, `165,485,952` params, `local_swa_window = 128`, `is_synthetic_fixture = false`, `validation_status: VALID`)
- **SHA-256:** `d3ffa55b2fb6042c998d65d6b5f2727f807556668cf0873870a1196b402d9e7c`
- **Standalone CLI FP32 CPU-vs-Metal Parity (`recgen --release-lower-encoders`, 16 tok):** **`PASS`** (`overall = 5.531e-5 <= 1.0e-4`, `prefill = 2.480e-5`, `decode = 5.531e-5`, `tokens match = true`, `counters_match = true`, `0` lower-encoder dispatches, `driver = 692.1 -> 542.6 MB`).

### 3.1 `--kv-quant f32` vs `--kv-quant i8` Live A/B (`--mode recgen --release-lower-encoders`, `max_seq = 8,192`)

| Prompt & Quant Mode | `--kv-quant` | Output Parity vs `f32` KV (`64` tok) | `enc_kv_alloc` (Top `KV^(2)` at `8,192`) | `enc_kv_logical` (Active) | Pre-Release `tracked_alloc` | Post-Release `driver_current` | TTFT / Prefill | Decode `tok/s` | Lower Enc Decode Disp. |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| Short (`5` tok), `--quant i8` | `f32` | Reference | `5,505,024 B` (`1.00×`) | `43,008 B` | `302.0 MB` | `227.4 MB` | `13.39 ms` / `373.3 tok/s` | `887.2` | `0` |
| Short (`5` tok), `--quant i8` | **`i8`** | **100% identical** | **`1,474,560 B` (`3.73×`↓)** | **`11,424 B` (`3.76×`↓)** | **`281.8 MB` (`-20.2 MB`)** | **`223.4 MB` (`-4.0 MB`)** | **`13.27 ms`** / `376.7 tok/s` | **`909.3`** | **`0`** |
| Long (`2,101` tok), `--quant i8-nax16` | `f32` | Reference | `5,505,024 B` (`1.00×`) | `1,451,520 B` | `302.0 MB` | `227.4 MB` | `214.77 ms` / `9,782.7 tok/s` | `743.2` | `0` |
| Long (`2,101` tok), `--quant i8-nax16` | **`i8`** | **100% identical** | **`1,474,560 B` (`3.73×`↓)** | **`385,560 B` (`3.76×`↓)** | **`281.8 MB` (`-20.2 MB`)** | **`223.4 MB` (`-4.0 MB`)** | **`213.88 ms`** / **`9,823.2 tok/s`** | **`741.0`** | **`0`** |

*(In both `5`-token and `2,101`-token runs, `dec_kv_alloc` (`1,490,944 B`) and `swa_ring_alloc` (`1,392,640 B`, capped at `129` slots) remain exact FP32 and strictly `O(1)`. Pre-release lower `enc_kv[0]` also shrinks `3.76×` from `22.02 MB` to `5.85 MB`, cutting peak prefill session memory by `-20.2 MB`.)*

---

## 4. Explicit Sub-Feature KEEP / DROP Verdicts (Rung 2)

| Sub-Feature | Measured Evidence | Verdict | Notes / Next-Rung Guidance |
|---|---|---|---|
| **`T = 512 (> 4 × W)` Long-Context Distillation** | Drives `val_ppl_512` `50.354 -> 43.025` (`-14.6%`) and `val_ppl_64` `81.060 -> 71.600` (`-11.7%`) while sustaining `18,385 tok/s` and keeping `+112.47%` coarse-prefix utilization. | **KEEP** | Make `T = 512` standard for all `W = 128` runs going forward. |
| **Norm-Aware JEPA/EMA `L_rec` (`--rec-loss-mode jepa-smooth-l1`, `ema=0.996`)** | Cuts `lrec_cos` `-28.7%` (`0.0641 -> 0.0457`), cuts `lrec_jepa` `-28.6%` (`0.1155 -> 0.0825`), cuts short-prompt `192`-tok bottleneck `cos_dist` `5.48×` (`0.5611 -> 0.1024`), negligible step-time cost. | **KEEP** | Strictly opt-in (`--rec-loss-mode`), zero inference cost, canonical `cosine` untouched. |
| **1-Step `RecGen` Scheduled Latent Rollout (`--rec-scheduled-p 0.30`)** | Jointly with JEPA/EMA + `T=512`, collapses `160+192=352`-tok WikiText-2 `RecGen` drift from `KL=5.4447 / 15.1% agree` to **`KL=0.0001 / 100.0% agree`** at zero inference cost. | **KEEP** | Honest caveat: Rung 2 tested JEPA/EMA + `p=0.30` + `T=512` jointly, and 5-tok prompt forked at step `137`; if Rung 3 tunes further, isolate `p=0.30` vs `p=0.50` / `alpha=0.5`. |
| **Symmetric Per-Token-Per-Head INT8 Global `KV` (`--kv-quant i8`)** | Exact `3.73×` `enc_kv_alloc` / `3.76×` `enc_kv_logical` reduction (`-20.2 MB` peak / `-4.0 MB` post-release at `8,192` ctx), 100% character-identical 64-tok outputs on both `5`-tok & `2,101`-tok prompts, zero retraining, zero speed penalty (`909.3` & `741.0 tok/s`), `0` lower dispatches. | **KEEP** | Strictly opt-in (`--kv-quant i8`), canonical `f32` untouched, 100% dual-release compatible. |

---

## 5. Unedited Verbatim BPE Completions (`smolphoton-135m-rung2.rfrt`, 64 Greedy Tokens)

### Prompt 1: `"The history of science is"`
- **Rung 2 FP32 `HierGen` AND `RecGen` (character-for-character identical):**  
  `"The history of science is a very important part of the history of the history of the history.\nThe history of the history of the history of the history of the history of the history of the history of the history of the world.\nThe history of the history of the history of the world is the first time the history of the history of"`
- **Rung 2 Standalone CLI `--quant i8 --mode recgen --release-lower-encoders` (`--kv-quant f32` AND `--kv-quant i8` character-for-character identical):**  
  `"The history of science is a very important part of the history of the history of the history.\nThe history of the history of the history of the history of the history of the world is the first time the history of the history of the world. The first time the period of the period is the period of the period, and the period is"`

### Prompt 2: `"In the early twentieth century,"`
- **Rung 2 FP32 `HierGen` AND `RecGen` (character-for-character identical):**  
  `"In the early twentieth century, the United States had a large number of states in the United States. The United States had a large number of states in the United States, with a population of 10,000,000,000,000,000,000,000,"`
- **Rung 2 Standalone CLI `--quant i8 --kv-quant i8 --mode recgen --release-lower-encoders`:**  
  `"In the early twentieth century, the United States had a large number of states in the United States. The United States had a large number of states in the United States, and the states had a large number of states. The states had a large number of states, with a population of 100,000,000,"`

### Prompt 3 (`2,101` Tokens Ending With `"...Today, modern science integrates"`):
- **Rung 2 Standalone CLI `--quant i8-nax16 --mode recgen --release-lower-encoders` (`--kv-quant f32` AND `--kv-quant i8` character-for-character identical):**  
  `"...Today, modern science integrates the computational and computational modeling of the quantum data, and advances in the computational modeling of the quantum data.\nThe first step in the development of the quantum computing is to develop a quantum-based quantum algorithm that uses a quantum-based algorithm to generate a quantum-based quantum algorithm. The first step is to develop a"`

*(Honest Qualitative Observation: Rung 2 now tracks the semantic domain of the prompt cleanly — including `"the United States"` on Prompt 2 and `"computational modeling of the quantum data"` after 2,101 tokens of scientific history — though `temp = 0` greedy decoding still falls into repetition loops, just as the dense `SmolLM2-135M` teacher itself does.)*

---

## 6. Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`minos 26.0`, native Apple frameworks only via `otool -l` & `otool -L`)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (live Apple M5 Max): **128/128 tests passed** (all 123 existing canonical/vision/SWA tests untouched & passing + 5 new Rung 2 tests in `tests/rung2_test.zig`, `live_buffer_count == 0`).

---

## 7. Rung 3: Looped Top Coarse Encoder `enc[2]` (`R = 3`) with LPT Recursion-1 Shared KV — Matched-Token A/B vs `R = 1`

### 7.1 Strictly Controlled Experimental Design

To prevent confusing `+6.13M` additional training tokens with an architectural gain, both arms were resumed from the exact same Rung 2 checkpoint (`smolphoton-135m-rung2.rfrt`, `val_ppl_64 = 71.600`, `val_ppl_512 = 43.025`) under **identical** corpus, seed (`3042`), token budget (`750` steps × `B=16` × `T=512` = `6,132,000` tokens), optimizer, LR schedule (`phase2_lr = 0.0004`, `backbone_lr_scale = 0.35`, `vocab_lr_scale = 0.15`, `--unfreeze-vocab`), and distillation losses (`--kl-mode full`, `--rec-loss-mode jepa-smooth-l1`, `--rec-ema-decay 0.996`, `--rec-scheduled-p 0.30`, `--alpha 0.25`):
- **Control (`R = 1`):** `smolphoton-135m-rung3-ctrl-r1.rfrt` (`165,485,952` params, SHA-256 `21dcb68da6233b7d2dcd4b84336e6ae7ddc2dbb25160bdcedeebb59103148790`)
- **Treatment (`R = 3` + LPT Shared KV):** `smolphoton-135m-rung3-loop-r3.rfrt` (`165,485,954` params = `+2` learned FP32 scalars `top_enc_loop.{in,out}_alpha`, `--loop-lr-scale 10.0`, SHA-256 `153224bcb6a0a23888b72ea2d2dc25f773d162b5e853e6f2f2200c9a3b77e721`)

**Live Zero-Shock Retrofit Verification (Step 0 & Step 1):** Upgrading `smolphoton-135m-rung2.rfrt` from `R = 1 -> 3` with `in_alpha = 0.0` (`g_in = 0.5`) and `out_alpha = 0.0` (`g_out = 0.0`) produced **bit-identical** FP32 starting validation metrics (`val_nll = 4.2711`, `val_ppl_64 = 71.600`, `val_lrec = 0.0964`) and identical Step-1 training loss (`nll = 4.0125`, `kl = 0.4963`, `gnorm = 0.80`) on 165.5M parameters.

### 7.2 Matched-Token Training Trajectory & Final Comparison (`+6.13M` Tokens)

| Step | Cumulative New Tokens | Control `R = 1` `val_ppl_64` (`tok/s`) | Treatment `R = 3` `val_ppl_64` (`tok/s`) |
|---:|---:|---:|---:|
| `0` (Rung 2 Start, FP32) | `0` | `71.600` (`—`) | `71.600` (`—`, exact zero-shock!) |
| `150` | `1,226,400` | `71.41` (`18,299`) | `71.39` (`17,892`) |
| `300` | `2,452,800` | `70.80` (`18,323`) | `70.80` (`17,917`) |
| `450` | `3,679,200` | `70.96` (`18,331`) | `71.00` (`17,920`) |
| `600` | `4,905,600` | `69.35` (`18,337`) | `69.32` (`17,927`) |
| `750` (Final FP32) | **`6,132,000`** | **`69.225`** (`18,342`, `334.3 s`) | `69.220` (`17,931`, `342.0 s`, `-2.2%`) |

**Final Evaluation Comparison (Exact FP32, Identical Splits):**
- **Learned Loop Gates (`R = 3`):** `in_alpha = +0.13723` (`g_in = 0.53425`), `out_alpha = -0.17238` (`g_out = -0.17069`). Exact BPTT gradients opened the gate cleanly (`|g_out| = 0.171`), yet the optimizer pushed `out_alpha` *slightly negative* rather than learning constructive multi-pass refinement over `750` steps on a pretrained `enc[2]` manifold already co-adapted for single-pass `R = 1`.
- **Short & Long Perplexity:** `val_ppl_64`: `69.225` (`R=1`) vs `69.220` (`R=3`, `-0.005` noise); `val_ppl_512`: **`41.325`** (`R=1`) vs **`41.325`** (`R=3`, **`0.000` difference**). **100% of the Rung 2 -> Rung 3 perplexity improvement (`71.600 -> 69.225` and `43.025 -> 41.325`) came from the `+6.13M` extra tokens, NOT from looping `enc[2]`.**
- **Coarse-Prefix Utility (`conv[1]` Zeroed at `T = 512`):** Identical (`+111.90%` / `+0.7510` nats on `R=1` vs `+111.92%` / `+0.7511` nats on `R=3`).
- **`192`-Token Long-Horizon `RecGen` Drift:** Worse on `R = 3` on the `160`-token WikiText-2 validation prompt (`KL = 6.1558`, `agree = 13.5%`, `first_div = 20`) compared to `R = 1` (`KL = 3.4465`, `agree = 46.9%`, `first_div = 89`). *(Honest secondary observation for Rung 4: both `R=1` and `R=3` saw `T=512` `lrec_cos` creep from `0.0457 -> 0.0547` under `alpha = 0.25`, causing earlier long-horizon greedy forks than Rung 2; raising `alpha` or scheduled rollout probability `p` in Rung 4 is worth investigating.)*

### 7.3 Standalone `./zig-out/bin/refract` Live Verification & Exact `1×` KV Invariance (Apple M5 Max)

Both checkpoints pass `refract inspect` (`validation_status: VALID`, `RFRT v2`, `is_synthetic_fixture: false`) and FP32 CPU-vs-Metal `refract parity --mode recgen --release-lower-encoders --max-tokens 16`:
- **`ctrl-r1` (`R = 1`):** `PASS` (`overall = 5.054e-5 <= 1.0e-4`, `tokens match = true`, `counters_match = true`, `0` lower dispatches, `driver = 692.1 -> 542.6 MB`, `3,455` dispatches, `41.26 ms`).
- **`loop-r3` (`R = 3`):** `PASS` (`overall = 6.676e-5 <= 1.0e-4`, `tokens match = true`, `counters_match = true`, `0` lower dispatches, `driver = 692.1 -> 542.6 MB`, `3,629` dispatches, `42.88 ms`).

**Live `--quant i8 --kv-quant i8 --mode recgen --release-lower-encoders --stats` Comparison (`max_seq = 8,192`, `64` greedy tokens):**

| Prompt & Model | `enc_kv_alloc` (`8,192` ctx) | `enc_kv_logical` (Active) | Post-Release `tracked_alloc` / `driver_current` | TTFT / Prefill | Decode `tok/s` | Lower Enc Disp. |
|---|---:|---:|---:|---|---:|---:|
| `5`-tok prompt, **Control `R = 1`** | `1,474,560 B` (`1.00×`) | `11,424 B` (`1.00×`) | `222.7 MB` / `223.4 MB` | `13.20 ms` / `378.8 tok/s` | **`896.7`** | `0` |
| `5`-tok prompt, **Treatment `R = 3`** | **`1,474,560 B` (`1.00×`)** | **`11,424 B` (`1.00×`)** | **`222.7 MB` / `223.4 MB`** | `13.39 ms` (`+1.4%`) / `373.4 tok/s` | `861.4` (`-3.9%`) | `0` |
| `2,285`-tok prompt, **Control `R = 1`** | `1,474,560 B` (`1.00×`) | `416,976 B` (`1.00×`) | `222.7 MB` / `223.4 MB` | `241.86 ms` / `9,447.5 tok/s` | **`752.6`** | `0` |
| `2,285`-tok prompt, **Treatment `R = 3`** | **`1,474,560 B` (`1.00×`)** | **`416,976 B` (`1.00×`)** | **`222.7 MB` / `223.4 MB`** | `247.26 ms` (`+2.2%`) / `9,241.3 tok/s` | `686.8` (`-8.7%`) | `0` |

*(LPT Recursion-1 shared KV proves exact byte-for-byte `1.00×` KV memory invariance (`1,474,560 B` allocated, `416,976 B` active at `2,285` tokens, `0 B` extra GPU residency) while incurring `-3.9%` short-prompt / `-8.7%` long-prompt decode overhead from running `enc[2]` `3×` per 16-token coarse boundary.)*

### 7.4 Explicit Rung 3 Verdict & Champion Promotion

| Sub-Feature | Measured Evidence (Matched-Token A/B, `+6.13M` tok) | Verdict | Active Champion for Rung 4 |
|---|---|---|---|
| **Looped Top Coarse Encoder `enc[2]` (`R = 3`) + LPT Recursion-1 Shared KV (`--top-loops 3`)** | Exact `0.000` `val_ppl_512` gain (`41.325` vs `41.325`), `-0.005` `val_ppl_64` noise (`69.220` vs `69.225`), worse `160`-tok `RecGen` drift (`13.5%` vs `46.9%` agree), `-2.2%` train speed, `-3.9%` to `-8.7%` decode speed (despite exact `1.00×` KV memory & verified zero-shock retrofit / BPTT math). | **DROP from default (KEEP strictly opt-in via `--top-loops R`, default `1`)** | Promote **Control `R = 1`** (`zig-out/models/smolphoton-135m-rung3-ctrl-r1.rfrt`, `val_ppl_64 = 69.225`, `val_ppl_512 = 41.325`) as active Rung 4 starting checkpoint! |

### 7.5 Rung 3 Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`minos 26.0`, native Apple frameworks only via `otool -l` & `otool -L`)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (live Apple M5 Max): **133/133 tests passed** (all 128 existing canonical/vision/SWA/Rung-2 tests untouched & passing + 5 new Rung 3 tests in `tests/rung3_test.zig` covering zero-shock identity, non-zero causality & exact `1×` KV invariance, CPU/Metal/INT8/INT8-KV/lower-release parity, `RFRT` v2 `FLAG_HAS_LOOPED_TOP_ENCODER` anti-spoofing, and exact BPTT central finite-diff + CPU-vs-Metal gradient parity, `live_buffer_count == 0`).

---

## 8. Rung 4 — Lossless 4-Token Parallel MTP Self-Speculation inside `dec[1]` (`ADR-0005`)

### 8.1 Design & Implementation

- **Contract:** [docs/adr/ADR-0005-dec1-chunk-mtp-speculation.md](../docs/adr/ADR-0005-dec1-chunk-mtp-speculation.md)
- **Config-gated (`mtp_num_heads: u32 = 0`):** `0` = disabled (zero extra parameters, 100% canonical PHOTON and Rung 1–3 untouched). When `K = 3` (for `C_1 = 4`), adds `3` FP32 matrices `mtp.head.{0..2}.proj` of shape `[576, 1152]` (`+1,990,656` params, `+7.96 MB` FP32 / **`+1.905 MiB` INT8**, `RFRT` v2 `FLAG_HAS_MTP_HEADS = 1 << 4`, `u16 mtp_num_heads` at `meta_bytes[30..32]`, stored in `core_decode_group`). Reuses the existing `dec[1].final_norm` and `lm_head` (zero duplicate 49K-vocab tables).
- **1-CB Fused Draft + Verify on Apple Silicon Metal:**
  - Stage A (`M = n_draft <= 3`): `z = concat(h_base, U_k^(1)[0])` -> parallel `delta_i = proj_i @ z` -> `h_draft_i = RMSNorm(h_base + delta_i)` -> single batched `lm_head` (`M = n_draft`) + GPU `argmax_rows_f32` (exact lowest-ID tie-breaking).
  - Stage B (`M = 1 + n_draft <= 4`): feeds `[tok_curr, d_1, ..., d_{n_draft}]` through `dec[1]` + `lm_head` + `argmax_rows_f32` in the **same Metal CommandBuffer** using coalesced small-M kernels (`matvec_small_m_f32` and `matvec_i8_per_row_small_m_f32`, reading each weight row once with `0.0` bit-exact parity vs `M = 1`).
  - Stage C: exact greedy prefix acceptance + exact `swa_kv` ring cursor (`W + 1 + K` slots) & `dec_kv` rollback (rejected draft KV slots never contaminate accepted state). Pending `W > 0` chunk rollovers fold into the next step's CB so every decode step (including `n_draft == 0` chunk boundaries) is strictly **1 CommandBuffer**.
- **Frozen-Backbone MTP Trainer (`--train-mtp-heads 3`):** Resumed from Rung 3 champion `smolphoton-135m-rung3-ctrl-r1.rfrt` (`val_ppl_64 = 69.225`, `val_ppl_512 = 41.325`), froze 100% of base PHOTON parameters, and trained ONLY `mtp.head.{0..2}.proj` for `1,500` steps (`B = 16, T = 512`, `12.26M` tokens from gitignored `distill-corpus-25m`, `240.8s` on Apple M5 Max BF16-NAX, `lr = 3e-3 -> 1e-4`, `0.2 CE + 0.8 Top-64 base-model KL` at `T = 1.0`).

### 8.2 Frozen-Backbone Training & Quality Verification

- Exported gitignored `/Users/sebastian/Developer/refract/zig-out/models/smolphoton-135m-rung4-mtp.rfrt` (`669,926,304 B`, `167,476,608` params, `mtp_num_heads = 3`, `is_synthetic_fixture = false`, `sha256 = 899ae27f854fde00e6b9bfd9e4e01277774711ebb1aeb119674bcd8821514458`).
- **`frozen_max_delta = 0.00e0`** across 100% of base PHOTON tensors.
- Base FP32 WikiText-2 validation PPL: **`val_ppl_64 = 69.225` (`delta = 0.000000`)**, **`val_ppl_512 = 41.325` (`delta = 0.000000`)**.
- Held-out WikiText-2 (`T = 512`) MTP head progression (`step 0 -> step 1500`):
  - Head `+1`: match `3.9% -> 26.7%`, KL `13.880 -> 2.428`
  - Head `+2`: match `2.2% -> 16.9%`, KL `15.142 -> 3.042`
  - Head `+3`: match `2.6% -> 13.3%`, KL `15.277 -> 3.312`
  - Chunk-start expected `tau`: `1.046 -> 1.343` tokens/step.
- Standalone `refract parity --mtp --mode recgen --release-lower-encoders --max-tokens 16`: **PASS** (`overall = 5.198e-5 <= 1e-4`, `tokens match = true`, `counters_match = true`, `lower_encoder_decode_dispatches = 0`, `metal_alloc_freed = 149,480,448 B`).

### 8.3 Live Apple M5 Max Speedup Benchmark (`--no-mtp` vs `--mtp`)

All runs serialized standalone via `./zig-out/bin/refract generate` on `smolphoton-135m-rung4-mtp.rfrt` (`--mode recgen --release-lower-encoders --kv-quant i8 --max-tokens 128 --stats`). Every single `--mtp` run produced **128/128 bit-identical greedy tokens** to `--no-mtp`, `0` lower-encoder decode dispatches, and live INT8 post-release weight delta **`+1,997,568 B` (`+1.91 MiB`)** (`driver_current = 226.8 MB` vs Rung 3 `223.4 MB`, `+3.27 MiB` total including `+3` SWA ring slots & MTP scratch):

| Prompt | Quant | `--no-mtp` `decode_tok/s` | `--mtp` `decode_tok/s` | Net Speedup | `tau` (tok/step) | Per-Head Accept (`+1` / `+2` / `+3`) | `decode_cbs` | Bit-Identical |
|---|---|---|---|---|---|---|---|---|
| Short (`5` tok) | `f32` | `733.3` | **`843.5`** | **`+15.0%`** (`1.15×`) | `1.407` | `36.2%` / `16.7%` / `12.9%` | `128 -> 92` | 128/128 |
| Short (`5` tok) | `i8` | `1116.7` | **`1166.5`** | **`+4.5%`** (`1.04×`) | `1.391` | `37.7%` / `18.0%` / `3.2%` | `128 -> 93` | 128/128 |
| Short (`5` tok) | `i8-nax16` | `1063.9` | **`1159.3`** | **`+9.0%`** (`1.09×`) | `1.391` | `37.7%` / `18.0%` / `3.2%` | `128 -> 93` | 128/128 |
| Prose (`38` tok) | `i8` | **`1052.6`** | `1049.4` | `-0.3%` (`1.00×`) | `1.231` | `24.7%` / `9.3%` / `0.0%` | `128 -> 105` | 128/128 |
| Long WT2 (`2,648` tok) | `f32` | **`716.1`** | `685.4` | `-4.3%` (`0.96×`) | `1.153` | `19.8%` / `1.6%` / `0.0%` | `128 -> 112` | 128/128 |
| Long WT2 (`2,648` tok) | `i8` | **`949.5`** | `929.6` | `-2.1%` (`0.98×`) | `1.174` | `22.8%` / `1.6%` / `0.0%` | `128 -> 110` | 128/128 |
| Long WT2 (`2,648` tok) | `i8-nax16` | **`938.2`** | `929.2` | `-1.0%` (`0.99×`) | `1.174` | `22.8%` / `1.6%` / `0.0%` | `128 -> 110` | 128/128 |

### 8.4 Root-Cause Diagnosis & Honest Verdict

- **Why parallel single-projection MTP wins at `tau >= 1.39` (`+4.5%` to `+15.0%`) but loses at `tau = 1.15–1.23` (`-0.3%` to `-4.3%`):**
  1. **`lm_head` bandwidth dominance at 135M scale:** For SmolLM2's `49,152`-token vocabulary, `lm_head` in INT8 is `28.5 MB` — nearly **49%** of total per-token decode bandwidth (`dec[1]` 7 layers ≈ `30 MB`). Running `lm_head` twice per step (Stage A draft + Stage B verify) reads `~89 MB/step` vs `58.5 MB/tok`, setting a bandwidth break-even around `tau ≈ 1.30` (`f32`) / `1.35` (`i8`). (At `1B–7B` scale where `dec[1]` dominates `lm_head` by `8–10×`, `tau = 1.34` would already yield `+25–30%` wall-clock speedup.)
  2. **Missing token-embedding conditioning (`tok_curr`, `d_1`):** Purely parallel heads conditioned only on `(h_base, U_k^(1)[0])` must predict `t_{p+1}, t_{p+2}, t_{p+3}` without seeing `embed(tok_curr)` (which is already known at draft time!) or `embed(d_1)`, capping long-context prose acceptance at `19.8–22.8%` (`+1`) and `1.6%` (`+2`).
- **Honest Verdict: DROP FROM DEFAULT (KEEP OPT-IN via `--mtp`).**
  - Because `--mtp` does not beat standard 1-token `dec[1]` across all workloads on live Apple M5 Max (`+4.5%` to `+15.0%` on short prompts, but `-1.0%` to `-4.3%` on 2,648-token WikiText-2 prose), CLI default `enable_mtp` is set to `false` (opt-in via explicit `--mtp`).
  - All Rung 4 infrastructure (`RFRT` v2 `FLAG_HAS_MTP_HEADS`, coalesced small-M FP32/INT8 kernels, 100% lossless CPU/Metal 1-CB speculation + SWA rollback, frozen-backbone MTP trainer, and `tests/rung4_test.zig`) is retained cleanly with zero regression on canonical PHOTON and Rung 1–3 (`138/138` tests pass).
  - Active quality & speed champion remains `smolphoton-135m-rung3-ctrl-r1.rfrt` (`val_ppl_64 = 69.225`, `val_ppl_512 = 41.325`), with `smolphoton-135m-rung4-mtp.rfrt` available for opt-in `--mtp` workloads (`0.000` PPL delta).
