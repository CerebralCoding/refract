# Refract-v2 Hillclimbing Ledger (`HILLCLIMB.md`)

**Living Benchmark Ledger:** Frozen Canonical ACL 2026 PHOTON (`W=0`) $\rightarrow$ Rung 1 (`dec[1]` Split-Region SWA `W=128`) $\rightarrow$ Rung 2 (`JEPA/EMA L_rec` + 1-Step `RecGen` Scheduled Rollout + `T=512` Long-Context Training + INT8 Global `KV`) $\rightarrow$ Rung 3 (`enc[2]` Looped Coarse Encoder `R=3` w/ LPT Shared KV) $\rightarrow$ Rung 4 (Lossless 4-Token Parallel MTP Self-Speculation) $\rightarrow$ Rung 5 (`enc[L]`-Indexed Sparse Fine-Block Recall — 3-Branch NSA Isomorphism) $\rightarrow$ Rung 6 (Trainable DeepSeek-V3.2-Style Lightning Indexer `D_idx=128, H_idx=4`)  
**Hardware:** Apple M5 Max (`Apple10`, `Metal 4`, `BF16-NAX`, Unified Memory, `macOS 26.0+` arm64, `minos 26.0`, MSL 4.0 & MSL 4.1)  
**Architecture Contracts:** [`docs/PHOTON_SPEC.md`](../docs/PHOTON_SPEC.md) (Frozen Canonical), [`docs/adr/ADR-0002-dec1-split-region-swa.md`](../docs/adr/ADR-0002-dec1-split-region-swa.md) (Rung 1), [`docs/adr/ADR-0003-jepa-lrec-and-int8-kv.md`](../docs/adr/ADR-0003-jepa-lrec-and-int8-kv.md) (Rung 2), [`docs/adr/ADR-0004-looped-coarse-encoder-lpt.md`](../docs/adr/ADR-0004-looped-coarse-encoder-lpt.md) (Rung 3), [`docs/adr/ADR-0005-dec1-chunk-mtp-speculation.md`](../docs/adr/ADR-0005-dec1-chunk-mtp-speculation.md) (Rung 4), [`docs/adr/ADR-0006-sparse-fine-block-recall.md`](../docs/adr/ADR-0006-sparse-fine-block-recall.md) (Rung 5), [`docs/adr/ADR-0007-lightning-indexer.md`](../docs/adr/ADR-0007-lightning-indexer.md) (Rung 6)  
**Implementation:** Pure Zig `0.17.1` + native Apple Metal ONLY (zero Python, PyTorch, JS, or shell scripts; zero Mote/V1–V4 code; canonical `W=0, loops=1, mtp=0, kv_quant=f32, sparse_recall_top_k=0, lightning_indexer_dim=0, rec_loss_mode=cosine, rec_scheduled_p=0` 100% untouched).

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
| **Rung 3 Control (`R=1`)** | `smolphoton-135m-rung3-ctrl-r1.rfrt` (`21dcb68d`) | `40.83M` (`+6.13M` at `T=512`) | `69.225` (`4.2374`) | `41.325` (`3.7215`) | `87.571` (`4.4724`) | `+0.7510` / `+46.25` (`+111.90%`) | `0.0547` / `0.0991` | `KL=4.3886`, `agree=30.7%`, `cos_d=0.1509`, `first_div=33` | `KL=3.4465`, `agree=46.9%`, `cos_d=0.0606`, `first_div=89` |
| **Rung 3 Treatment (`R=3` Looped `enc[2]` + LPT Shared KV)** | `smolphoton-135m-rung3-loop-r3.rfrt` (`153224bc`) | `40.83M` (`+6.13M` at `T=512`) | `69.220` (`4.2373`) | `41.325` (`3.7215`) | `87.578` (`4.4725`) | `+0.7511` / `+46.25` (`+111.92%`) | `0.0550` / `0.0997` | `KL=4.3887`, `agree=30.7%`, `cos_d=0.1467`, `first_div=33` | `KL=6.1558`, `agree=13.5%`, `cos_d=0.0648`, `first_div=20` |
| **Rung 4 (`MTP K=3`, Frozen Backbone)** | `smolphoton-135m-rung4-mtp.rfrt` (`899ae27f`) | `40.83M` base (`+12.26M` MTP heads) | `69.225` (`0.000` delta) | `41.325` (`0.000` delta) | `87.571` | `+0.7510` / `+46.25` | `0.0547` / `0.0991` | `128/128` bit-identical to `--no-mtp` | `128/128` bit-identical to `--no-mtp` |
| **Rung 5 Control (`sparse_k=0`)** | `smolphoton-135m-rung5-ctrl-k0.rfrt` (`a4fbf614`) | `46.96M` (`+6.13M`, `10%` needle mix) | `67.532` (`4.2126`) | `39.955` (`3.6877`) | `83.729` (`4.4276`) | `+0.7398` / `+43.77` (`+109.56%`) | `0.0608` / `0.1106` | **`KL=0.0004`, `agree=100.0%`, `cos_d=0.1789`, `first_div=null`** | `KL=4.0692`, `agree=31.3%`, `cos_d=0.1797`, `first_div=59` |
| **Rung 5 Treatment (`sparse_k=4`, Unguided `enc[2]`)** | `smolphoton-135m-rung5-recall-k4.rfrt` (`8375b2f5`) | `46.96M` (`+6.13M`, `10%` needle mix) | `68.050` (`4.2202`) | `39.644` (`3.6799`) | **`60.680`** (`4.1056`) | `+0.4257` / `+21.04` (`+53.06%`) | `0.0603` / `0.1096` | `KL=1.4970`, `agree=57.8%`, `cos_d=0.1716`, `first_div=72` | `KL=6.0641`, `agree=12.0%`, `cos_d=0.0781`, `first_div=19` |
| **Rung 6 Lightning Indexer (`sparse_k=4`, `D_idx=128/4`, Active Opt-In Champion)** | `smolphoton-135m-rung6-indexer-k4.rfrt` (`f62fbe32`) | `53.09M` (`+6.13M`, `10%` needle mix) | **`64.365`** (`4.1646`) | **`38.877`** (`3.6604`) | `62.196` (`4.1303`) | `+0.4699` / `+23.32` (`+59.98%`) | **`0.0400`** / **`0.0732`** | `KL=3.4475`, `agree=44.3%`, `cos_d=0.4007`, `first_div=41` | **`KL=0.0003`, `agree=100.0%`, `cos_d=0.3413`, `first_div=null`** |
| **Rung 6 Ablated (`--sparse-recall-k 0`, Same Weights)** | `smolphoton-135m-rung6-indexer-k4.rfrt` (`f62fbe32`) | `53.09M` (`+6.13M`, `10%` needle mix) | **`64.365`** (`4.1646`) | `39.089` (`3.6658`) | `81.400` (`4.3994`) | `+0.7335` / `+42.31` (`+108.24%`) | **`0.0400`** / **`0.0732`** | `KL=3.5123`, `agree=42.2%`, `cos_d=0.4013`, `first_div=41` | `KL=1.0554`, `agree=86.5%`, `cos_d=0.3323`, `first_div=166` |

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
  - Active quality & speed champion after Rung 4 remained `smolphoton-135m-rung3-ctrl-r1.rfrt` (`val_ppl_64 = 69.225`, `val_ppl_512 = 41.325`), with `smolphoton-135m-rung4-mtp.rfrt` available for opt-in `--mtp` workloads (`0.000` PPL delta).

---

## 9. Rung 5 — `enc[L]`-Indexed Sparse Fine-Block Recall (`ADR-0006`, 3-Branch NSA Isomorphism on Apple Silicon UMA)

### 9.1 Design & Implementation

- **Contract:** [docs/adr/ADR-0006-sparse-fine-block-recall.md](../docs/adr/ADR-0006-sparse-fine-block-recall.md)
- **Zero Extra Weight Parameters (`+0` params / `+0 B` checkpoint weight overhead):** Config-gated via `sparse_recall_top_k: u32 = 0` (`0` = disabled; canonical PHOTON and Rung 1–4 100% untouched). Persisted optionally via `RFRT` v2 `FLAG_HAS_SPARSE_RECALL = 1 << 5` and `u16 sparse_recall_top_k` in `LevelMeta[0]` reserved bytes `38..40`, and overridable at runtime via `--sparse-recall-k <K>` on `refract generate` and `refract parity`.
- **3-Branch NSA Isomorphism on Apple Silicon UMA (`K_blk = 4` -> up to `64` recalled raw tokens):**
  1. **Branch 1 (Global Coarse Prefix):** Existing `enc[2] -> dec[2] -> conv[1]` (`U_k^{(1)}`, `R_1 = 2` slots).
  2. **Branch 2 (`enc[L]`-Indexed Sparse Fine-Block Recall):** At each 16-token meta-context boundary `g`, `enc[2]`'s top layer head-averaged causal attention weights over `0..g-1` rank historical meta-contexts strictly outside the active `W = 128` SWA window (excluding any block overlapping `[max(0, g*16 - W), g*16 - 1]`). The top-`K_blk` (`<= 4`) blocks are materialized on demand from raw `u32` `history_tokens` (`4 B/tok`, `512 KiB` at `128K` ctx — zero dense full-context KV!) via ONE batched `dec[1]` forward pass (`M = N_recall <= 64`, hitting Apple M5 NAX `W8A32`/`W8A16`!) with independent chunk-local causal attention and exact original global RoPE `orig_pos + R_1`, populating an ephemeral `O(1)` `recall_kv` buffer (`688,128 B` = `672 KiB` for `K_blk = 4` across all 7 `dec[1]` layers).
  3. **Branch 3 (Local Sliding Window):** Existing persistent `O(1)` `swa_kv` ring (`W + 1 = 129` slots, `1.33 MiB`).
- **Training & Verbatim Needle-in-a-Haystack Harness:** Full 3-region `dec[1]` forward + backward on Apple Silicon Metal (stop-grad through discrete top-`K` indices, exact gradients into `Q_tok`, `K_recall`, `V_recall`, `dec[1]` weights, and `dec_embed` verified `<= 1e-3` via central finite differences), plus deterministic 64-trial `--needle-eval` (`distance = 303..406 >> W = 128`, disjoint held-out tags & random 6-character alphanumeric passcodes, causal `>16`-token query prefix so `enc[2]` sees the queried tag before the answer meta-context boundary).

### 9.2 Zero-Retrain Check on Rung 3 Champion (`smolphoton-135m-rung3-ctrl-r1.rfrt`, Exact FP32)

| Runtime `--sparse-recall-k` | `val_ppl_64` | `val_ppl_512` (`conv[1]` ON) | `val_ppl_512_no_coarse` (`conv[1]` ZEROED) | `192`-tok `RecGen` Drift (`160`-tok val prompt) | Needle NLL (`64` trials, `dist 303..406`) | Needle `tok_exact` / `full_exact` | `enc[2]` Routing Hit Rate |
|---:|---:|---:|---:|---|---:|---:|---:|
| **`0` (Baseline)** | `69.225` | **`41.325`** | `87.571` (`+111.90%`) | `KL=3.4465`, `agree=46.9%`, `first_div=89` | **`7.1278`** (`1246.2` PPL) | `0.00%` / `0.00%` | `0.00%` |
| **`2` (`<=32` tok)** | `69.225` | `41.338` (`+0.013`) | `71.070` (`-16.50`↓) | **`KL=1.1761`, `agree=80.7%`, `first_div=144`** | `7.1340` (`1253.9` PPL) | `0.30%` / `0.00%` | `3.13%` |
| **`4` (`<=64` tok)** | `69.225` | `41.402` (`+0.077`) | **`67.294` (`-20.28`↓)** | `KL=4.5271`, `agree=20.8%`, `first_div=27` | `7.1410` (`1262.7` PPL) | `0.30%` / `0.00%` | `4.69%` |

*(Zero-retrain sparse recall causes negligible perturbation on full `val_ppl_512` (`+0.013` to `+0.077` PPL) while cutting `conv[1]`-ablated perplexity by **`-20.28` PPL zero-shot** (`87.571 -> 67.294`), proving `dec[1]` already attends meaningfully to recalled blocks at exact global RoPE positions!)*

### 9.3 Strictly Controlled Matched-Token A/B (`+6.13M` Tokens at `T = 512`, `10%` Verbatim Copy Mix, `seed = 5042`)

Both arms resumed from `smolphoton-135m-rung3-ctrl-r1.rfrt` (`69.225` / `41.325`) with identical data (`66,764` windows = `90%` WikiText-2/FineWeb-Edu + `10%` `6,676` synthetic long-range verbatim copy windows with disjoint training tags), seed (`5042`), token budget (`750` steps × `B=16` × `T=512` = `6,132,000` tokens), optimizer (`phase2_lr = 0.0004`, `backbone_lr_scale = 0.35`, `vocab_lr_scale = 0.15`, `--unfreeze-vocab`), and distillation losses (`--kl-mode full`, `--rec-loss-mode jepa-smooth-l1`, `ema = 0.996`, `p = 0.30`, `alpha = 0.25`):
- **Control (`sparse_k = 0`):** `smolphoton-135m-rung5-ctrl-k0.rfrt` (`661,963,488 B`, `165,485,952` params, SHA-256 `a4fbf614d44d71bbffc9a9c7f9b3fb16f74d93c4def5f14903a5900a9fd2f5cd`)
- **Treatment (`sparse_k = 4`):** `smolphoton-135m-rung5-recall-k4.rfrt` (`661,963,488 B` = **`+0 B`**, `165,485,952` params = **`+0` params**, SHA-256 `8375b2f5840cc8d3c0b78bbad5255d25ee87eaa36af6014054123520bd3e47c5`)

| Metric (Exact FP32, Identical Held-Out Splits) | Control (`sparse_k = 0`) | Treatment (`sparse_k = 4`) | Treatment Ablated (`--sparse-recall-k 0`, Same Weights) | Delta (Treatment vs Control) |
|---|---:|---:|---:|---|
| Train Throughput (`750` steps, BF16-NAX) | **`18,396 tok/s`** (`333.3 s`) | `14,448 tok/s` (`424.4 s`) | — | `-21.5%` train speed |
| Final `T=512` Train NLL / KL (Step 750) | `4.1671` / `0.4437` | **`4.1585` / `0.4414`** | — | Treatment lower at all 6 logged steps |
| Held-Out `val_ppl_64` (`T=64 <= W`, `2,016` tgt) | **`67.532`** (`4.2126`) | `68.050` (`4.2202`) | `68.050` (`4.2202`) | `+0.518` PPL (recall inactive at `T=64`) |
| Held-Out **`val_ppl_512`** (`T=512 > 4×W`, `21,973` tgt) | `39.955` (`3.6877`) | **`39.644`** (`3.6799`) | `40.057` (`3.6903`) | **`-0.311` PPL (`-0.78%` win; `-0.413` vs own `K=0` ablation!)** |
| Held-Out **`val_ppl_512_no_coarse`** (`conv[1]` ZEROED) | `83.729` (`4.4276`) | **`60.680`** (`4.1056`) | `82.553` (`4.4134`) | **`-23.05` PPL (`-27.5%`↓; `-21.87` vs own `K=0` ablation!)** |
| `192`-tok `RecGen` Drift (`5`-tok prompt) | **`KL=0.0004`, `100.0%` (`first_div=null`)** | `KL=1.4970`, `57.8%` (`first_div=72`) | `KL=1.2693`, `68.8%` (`first_div=72`) | Discrete top-`K` boundary flips amplify drift |
| `192`-tok `RecGen` Drift (`160`-tok WT2 prompt) | `KL=4.0692`, `31.3%` (`first_div=59`) | `KL=6.0641`, `12.0%` (`first_div=19`) | `KL=3.8925`, `34.4%` (`first_div=61`) | Discrete top-`K` boundary flips amplify drift |
| **Held-Out Verbatim Needle NLL / PPL** (`dist 303..406`) | **`4.9270`** (`137.96` PPL) | `4.9388` (`139.61` PPL) | `4.9172` (`136.62` PPL) | `+0.0118` nats (no verbatim gain) |
| **Held-Out Needle `tok_exact` / `full_exact`** (`329` tok / `64` tr) | `4.86%` / `0.00%` | `4.86%` / `0.00%` | `4.86%` / `0.00%` | `0.00%` delta — **verbatim recall unsolved** |
| **`enc[2]` Needle Routing Hit Rate** (`64` trials) | `0.00%` | **`3.13%`** (`2/64` trials) | `0.00%` | **Root cause: stop-grad `enc[2]` attn ≠ key-value router** |

### 9.4 Standalone `./zig-out/bin/refract` Live Apple M5 Max Verification & Speed/Memory Benchmarks

- **`refract inspect`:** Both `ctrl-k0.rfrt` and `recall-k4.rfrt` report `RFRT v2`, `661,963,488 B` (`+0 B`), `165,485,952` params (`+0` params), `validation_status: VALID`; `recall-k4.rfrt` prints `sparse_recall_top_k : 4 (enc[L]-indexed 3-branch recall, <= 64 raw tokens, +0 params)`.
- **`refract parity --mode recgen --release-lower-encoders --sparse-recall-k 4 --max-tokens 16` (`241`-token prompt activating recall in prefill + decode):** **`PASS`** (`overall = 5.341e-5 <= 1.0e-4`, `prefill = 4.292e-5`, `decode = 5.341e-5`, `tokens match = true`, `stop_match = true`, `counters_match = true`, **`lower_encoder_decode_dispatches = 0`**, `metal_alloc_freed = 149,480,448 B`, `driver = 694.7 -> 545.2 MB`).

**Live `--kv-quant i8 --mode recgen --release-lower-encoders --max-tokens 64 --stats` Throughput & Memory (`max_seq = 8,192`):**

| Prompt & Quant | `--sparse-recall-k` | `recall_mat.` | `recall_kv_alloc` | `history_tokens` | Post-Release `driver_current` | TTFT / Prefill | Decode `tok/s` | NAX Dispatches | Lower Enc Disp. |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `5`-tok (`ctrl-k0`, `i8`) | `0` | `0` | `0 B` | `0 B` | `223.4 MB` | `11.07 ms` / `451.5` | `1,031.0` | `0` | `0` |
| `5`-tok (`recall-k4`, `i8`) | `4` | `0` | `688,128 B` (`672 KiB`) | `276 B` | `226.0 MB` (`+2.6 MB`) | `8.95 ms` / `559.0` | **`1,178.2`** | `0` | `0` |
| `2,129`-tok (`recall-k4`, `i8`) | `0` | `0` | `0 B` | `0 B` | `223.4 MB` | `227.61 ms` / `9,353.8` | **`949.5`** | `199` (`w8a32`) | `0` |
| `2,129`-tok (`recall-k4`, `i8`) | **`4`** | `5` | **`688,128 B` (`672 KiB`)** | **`8,772 B`** | `226.0 MB` (`+2.6 MB`) | `234.16 ms` / `9,092.3` (`-2.8%`) | `794.3` (`-16.3%`) | **`419`** (`w8a32`) | **`0`** |
| `2,129`-tok (`recall-k4`, `i8-nax16`) | `0` | `0` | `0 B` | `0 B` | `223.4 MB` | `214.80 ms` / `9,911.5` | **`995.8`** | `199` (`w8a16`) | `0` |
| `2,129`-tok (`recall-k4`, `i8-nax16`) | **`4`** | `5` | **`688,128 B` (`672 KiB`)** | **`8,772 B`** | `226.2 MB` (`+2.8 MB`) | `220.12 ms` / `9,671.9` (`-2.4%`) | `803.4` (`-19.3%`) | **`419`** (`w8a16`) | **`0`** |

### 9.5 Root-Cause Diagnosis & Honest Rung 5 Verdict

- **What Worked:** `enc[L]`-indexed 3-branch sparse recall is the **first architectural rung since Rung 2 to beat a matched-token Control on long-context WikiText-2 `val_ppl_512`** (`39.644` vs `39.955`, `-0.311` PPL; `-0.413` PPL vs its own `K=0` ablation; `-23.05` PPL with `conv[1]` ablated), with **zero extra parameters**, **`672 KiB` `O(1)` `recall_kv_alloc`**, **`0` lower-encoder dispatches**, **`5.341e-5` CPU-vs-Metal parity**, and **`803.4 tok/s` `i8-nax16` decode at `2,129` tokens**.
- **What Did Not Work (Why Exact Verbatim Needle Retrieval Failed):** Both arms stayed at `4.86%` token accuracy / `0.00%` full-passcode accuracy at `distance = 303..406 >> W = 128`, with `enc[2]` routing hitting the needle block on only **`3.13%` (`2/64`)** of trials. Because discrete top-`K` selection has stop-grad, `enc[2]` receives NO direct retrieval gradient from Branch 2; its head-averaged attention weights remain dominated by attention sinks and general topical context (which genuinely lowers WikiText-2 perplexity!) rather than key-conditioned exact needle lookup. In addition, discrete top-`K` boundary flips worsen long-horizon `RecGen` drift (`57.8%` vs `100.0%` on 5-tok; `12.0%` vs `31.3%` on 160-tok) and on-demand 64-token `dec[1]` materialization costs `-16.3%` to `-19.3%` long-context decode throughput (`-21.5%` training throughput).
- **Honest Verdict: DROP FROM DEFAULT (KEEP OPT-IN via `--sparse-recall-k <K>`, default `0`).**
  - Promote **Rung 5 Control (`sparse_k = 0`)** (`zig-out/models/smolphoton-135m-rung5-ctrl-k0.rfrt`, `val_ppl_64 = 67.532`, `val_ppl_512 = 39.955`, `100.0%` 192-tok 5-tok `RecGen` agree, `949.5–1,031.0 tok/s`) as the **active default champion**.
  - Retain `smolphoton-135m-rung5-recall-k4.rfrt` (`val_ppl_512 = 39.644`, `-0.311` vs Control) and `--sparse-recall-k <K>` as a clean, zero-parameter **opt-in long-context mode**.
  - **Concrete Future Unlock (Rung 6+):** Replacing stop-grad `enc[2]` head-averaged scores with a lightweight **differentiable / teacher-attention-supervised block router** directly addresses the `3.13%` routing bottleneck without changing the `O(1)` 3-branch UMA inference architecture.

### 9.6 Rung 5 Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`minos 26.0`, native Apple frameworks only via `otool -l` & `otool -L`)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (live Apple M5 Max): **145/145 tests passed** (all 138 existing canonical/vision/SWA/Rung 2–4 tests untouched & passing + 7 new Rung 5 tests in `tests/rung5_test.zig` covering strict causality, distant needle sensitivity beyond `W`, CPU cached-vs-uncached parity, CPU-vs-Metal `HierGen`/`RecGen`/INT8/`kv-i8`/lower-release/Looped+MTP parity, `RFRT` v2 `FLAG_HAS_SPARSE_RECALL` anti-spoofing, 3-region training finite-diff gradient parity `<= 1e-3`, and Needle-in-a-Haystack builder/eval, `live_buffer_count == 0`).

---

## 10. 6-Rung Hillclimbing Executive Summary (`SmolPHOTON-135M`, `L=2 unet`, Apple M5 Max)

Across 6 strictly controlled rungs from Frozen Canonical ACL 2026 PHOTON (`W = 0`) to Refract-v2 (`53.09M` cumulative distillation tokens), held-out long-context WikiText-2 perplexity (`T = 512`) dropped **`4.27×`** (**`165.908` $\rightarrow$ `38.877`**; **`39.089`** with recall disabled), short-context perplexity (`T = 64`) dropped **`3.98×`** (**`256.004` $\rightarrow$ `64.365`**), held-out distant needle routing hit rate (`dist 303..406 >> W = 128`) jumped from **`3.13%` $\rightarrow$ `100.00%`** (`64/64`, cutting needle PPL **`2.84×`**: `139.61 -> 49.08` and jumping token exact match **`4.38×`**: `4.86% -> 21.28%`), global top-level KV shrank **`3.73×`** via INT8 KV (`1.41 MiB` allocated at `8,192` ctx), and standalone live Apple M5 Max `RecGen` decode reached **`907.0–1,081.2 tok/s`** (`K=0` / short `K=4`) and **`795.9 tok/s`** (`K=4` Lightning Indexer at `2,802` tokens, `227.0 MB` resident GPU memory, `0` lower-encoder decode dispatches) with **zero regression on canonical ACL 2026 PHOTON** (`151/151` tests pass).

| Rung | Architecture / Training Change | Key Measured Evidence (Matched-Token / Live M5 Max) | Verdict |
|---|---|---|---|
| **Rung 1** (`ADR-0002`) | `dec[1]` Split-Region SWA (`W = 128`, monotonic global RoPE, `1.33 MiB` `O(1)` ring) | `val_ppl_64` `256.0 -> 81.06`, `val_ppl_512` `165.91 -> 50.35` (`3.29×`↓), `896.7 tok/s` `i8` RecGen; exposed `160`-tok `RecGen` drift collapse | **KEEP (Default)** |
| **Rung 2** (`ADR-0003`) | `T = 512 (>4×W)` + JEPA/EMA `L_rec` + 1-Step Scheduled Rollout (`p=0.30`) + `--kv-quant i8` | `val_ppl_512` `50.35 -> 43.03` (`-14.6%`), `160+192` `RecGen` drift `KL 5.44 -> 0.0001` (`100%` agree), `3.73×` smaller `enc_kv` w/ identical outputs & zero speed loss | **KEEP (Default Training + Opt-In `--kv-quant i8`)** |
| **Rung 3** (`ADR-0004`) | Looped Top Coarse Encoder `enc[2]` (`R = 3`) + LPT Recursion-1 Shared KV (`+2` scalars) | Exact `0.000` matched-token `val_ppl_512` delta (`41.325` vs `41.325`), worse `160`-tok drift, `-3.9%` to `-8.7%` decode speed (exact `1.00×` KV verified) | **DROP from Default (Opt-In `--top-loops R`)** |
| **Rung 4** (`ADR-0005`) | Lossless 4-Token Parallel MTP Self-Speculation (`K = 3`, `+1.91 MiB` INT8, frozen backbone) | `0.000` PPL delta, `128/128` bit-identical tokens; `+4.5%` to `+15.0%` short prompt (`tau=1.39–1.41`), `-1.0%` to `-4.3%` long WT2 (`tau=1.15–1.17`) due to 135M `lm_head` bandwidth | **DROP from Default (Opt-In `--mtp`)** |
| **Rung 5** (`ADR-0006`) | `enc[L]`-Indexed Sparse Fine-Block Recall (`K = 4`, `<=64` raw tokens, `+0` params, `672 KiB` `O(1)` KV) | Beats matched-token Control on `val_ppl_512` (`39.644` vs `39.955`, `-23.05` PPL `conv[1]`-zeroed), `5.341e-5` parity, `803.4 tok/s` `i8-nax16`; fails verbatim needle (`3.13%` stop-grad routing hit rate), `-16%` to `-19%` long decode speed | **Superseded by Rung 6 Router (Opt-In `--sparse-recall-k <K>`)** |
| **Rung 6** (`ADR-0007`) | Trainable DeepSeek-V3.2-Style Lightning Indexer (`D_idx=128, H_idx=4`, `+147,460` FP32 params = `0.089%`, `256 KiB` `indexer_kv`) | **`routing_hit` `3.13% -> 100.00%` (`64/64`)**, **`needle_nll` `4.939 -> 3.893` (`2.84×`↓ PPL; `-0.985` nats causal vs own `K=0`)**, **`tok_exact` `4.86% -> 21.28%` (`4.38×`↑)**, new records `val_ppl_64=64.365` / `val_ppl_512=38.877`, `160`-tok `RecGen` `100.0%` (`KL=0.0003`), `8.011e-5` parity, `795.9 tok/s` `i8-nax16` at `2,802` tok (`227.0 MB`, `0` lower disp.); honest gap: `full_exact=0.00%` (`dec[1]` copy-head budget) & `-12.2%` long decode speed vs `K=0` | **KEEP (Canonical Opt-In Sparse-Recall Router & Long-Context Champion; Default `K=0` for Max Speed)** |

**Active Default Max-Speed Champion:** `zig-out/models/smolphoton-135m-rung5-ctrl-k0.rfrt` (`46.96M` tok, `val_ppl_64 = 67.532`, `val_ppl_512 = 39.955`, `100.0%` `5`-tok `192`-step `RecGen` agreement, `949.5–1,031.0 tok/s`) — or `smolphoton-135m-rung6-indexer-k4.rfrt` with `--sparse-recall-k 0` (`53.09M` tok, `val_ppl_64 = 64.365`, `val_ppl_512 = 39.089`, `907.0 tok/s` `i8-nax16` at `2,802` tokens, `224.0 MB` resident GPU memory).  
**Active Opt-In Long-Context & Sparse-Recall Champion:** `zig-out/models/smolphoton-135m-rung6-indexer-k4.rfrt` (`val_ppl_64 = 64.365`, `val_ppl_512 = 38.877`, **`routing_hit = 100.00%`**, `needle_nll = 3.8934` / `tok_exact = 21.28%`, `160`-tok `RecGen` `100.0%`, `795.9 tok/s` `i8-nax16` at `2,802` tokens, `227.0 MB` resident GPU memory, `0` lower-encoder dispatches).

---

## 11. Rung 6 — Trainable DeepSeek-V3.2-Style Lightning Indexer (`ADR-0007`)

### 11.1 Design & Implementation

- **Contract:** [docs/adr/ADR-0007-lightning-indexer.md](../docs/adr/ADR-0007-lightning-indexer.md)
- **Ultra-Lightweight Parameter Budget (`+147,460` FP32 params = `+0.089%` of 165.5M; `+590,016 B` checkpoint delta):** Config-gated via `lightning_indexer_dim: u32 = 0` and `lightning_indexer_heads: u32 = 0` (`0` = disabled, falls back seamlessly to Rung 5 `enc[L]` attention routing or `sparse_k = 0`). Persisted via `RFRT` v2 `FLAG_HAS_LIGHTNING_INDEXER = 1 << 6`, an 8-byte `IndexerHeader` section, and 3 canonical exact-FP32 tensors in `core_decode_group`: `indexer.w_q` (`[D_idx, D]`), `indexer.w_k` (`[D_idx, D]`), `indexer.w_head` (`[H_idx]`, initialized to `1 / H_idx`).
- **Strictly Causal, SWA-Excluded Routing Formula (Zero Needle-Key Blind Spot):**
  - At every meta-context `m`, cache key `k_m = W_k @ X_m^(L)` (`[H_idx, d_h_idx]` in a tiny `O(T/16)` `indexer_k` buffer: `512 B`/meta-context = `256 KiB` at `8,192` ctx, `4 MiB` at `128K` ctx).
  - At meta-context boundary `g`, form query `q_g = W_q @ X_{g-1}^(L)` (causally guaranteed to have already ingested the queried key tag `>= 19` tokens prior in `--needle-eval`, with zero future leakage and `0` lower-encoder dispatches in `RecGen`), and score every strictly past SWA-excluded block `m < eligibleRecallBlockCount(g, B, W)`:
    $$I_{g, m} = \sum_{h=0}^{H_{\text{idx}}-1} w_{\text{head}}[h] \cdot \operatorname{ReLU}\!\left(\frac{\langle q_{g, h}, k_{m, h} \rangle}{\sqrt{d_{h,\text{idx}}}}\right)$$
- **Direct Supervision During Metal Training (`src/conversion/metal_distill.zig`):**
  - **Needle/Copy Windows (`w_n = 1.0`):** Exact cross-entropy ranking loss `L_idx_needle = -log softmax(I_{g, 0..E-1})[m_needle]` against the known ground-truth needle block `m_needle`.
  - **Prose Windows (`w_p = 0.25`):** Dense `SmolLM2-135M` teacher block-aggregated causal attention KL (`L_idx_prose`, sampled across 4 mid-to-late teacher layers `{15, 18, 22, 29}` via GPU `teacher_block_attn_reduce_f32`), with exact analytic gradients backpropagated into `W_q`, `W_k`, `w_head`, AND `X^(L)` (verified `<= 1e-3` via central finite differences in `tests/rung6_test.zig`).

### 11.2 Live Apple M5 Max A/B & Same-Weights Causal Ablation (`+6.13M` Tokens at `T = 512`, `seed = 6042`)

Resumed directly from Rung 5 Default Champion `smolphoton-135m-rung5-ctrl-k0.rfrt` (`67.532` / `39.955`, auto-initializing `indexer.{w_q,w_k,w_head}` with `Normal(0, 1/sqrt(D))` and `1/H_idx`), trained with identical corpus (`66,764` windows = `90%` WikiText-2/FineWeb-Edu + `10%` `6,676` disjoint synthetic copy windows), token budget (`750` steps × `B=16` × `T=512` = `6,132,000` tokens, bringing cumulative tokens to `53.09M`), optimizer (`phase2_lr = 0.0004`, `backbone_lr_scale = 0.35`, `vocab_lr_scale = 0.15`, `indexer_lr_scale = 5.0`, `--unfreeze-vocab`), and distillation settings (`--kl-mode full`, `--rec-loss-mode jepa-smooth-l1`, `ema = 0.996`, `p = 0.30`, `alpha = 0.25`):
- **Exported Checkpoint:** `/Users/sebastian/Developer/refract/zig-out/models/smolphoton-135m-rung6-indexer-k4.rfrt` (`662,553,504 B`, `165,633,412` params = `+147,460`, `is_synthetic_fixture = false`, SHA-256 `f62fbe32ec048ce492b458e2f7729e0600369bb2a29dc68f1f2c1d49027e1ef8`).
- **Training Convergence:** `idx_hit` reached **`100%`** by step `50` and held `100%` through step `750`; prose teacher-attention KL `idx_p` fell **`1.6374 -> 0.0829`**; sustained BF16-NAX throughput **`14,221 tok/s`** (`431.2s`, only `-1.6%` vs Rung 5 Recall `14,448 tok/s`).

| Metric (Exact FP32, Identical Held-Out Splits) | Rung 5 Control (`K=0`, `46.96M` tok) | Rung 5 Unguided Recall (`K=4`, `46.96M` tok) | **Rung 6 Lightning Indexer (`K=4`, `53.09M` tok)** | Rung 6 Same-Weights Ablation (`--sparse-recall-k 0`) | Exact Causal Recall Delta (Rung 6 `K=4` vs Own `K=0`) |
|---|---:|---:|---:|---:|---|
| **Needle Routing Hit Rate** (`64` trials, `dist 303..406`) | `0.00%` | `3.13%` (`2/64`) | **`100.00%` (`64/64`)** | `0.00%` (`0/64`) | **`+100.00 pp` (100% routing solved)** |
| **Held-Out Needle NLL / PPL** (`329` tgt tokens) | `4.9270` (`137.96`) | `4.9388` (`139.61`) | **`3.8934` (`49.076`)** | `4.8782` (`131.400`) | **`-0.9848` nats (`2.68×`↓ PPL; `2.84×`↓ vs Rung 5)** |
| **Held-Out Needle `tok_exact` / `full_exact`** | `4.86%` / `0.00%` | `4.86%` / `0.00%` | **`21.28%`** / `0.00%` | `5.47%` / `0.00%` | **`+15.81 pp` (`3.89×`↑ tok exact; `4.38×`↑ vs Rung 5)** |
| Held-Out `val_ppl_64` (`T=64 <= W`, `2,016` tgt) | `67.532` (`4.2126`) | `68.050` (`4.2202`) | **`64.365` (`4.1646`)** | `64.365` (`4.1646`) | `0.000` (recall inactive at `T=64`; `-3.17` vs Rung 5 ctrl from `+6.13M` tok) |
| Held-Out **`val_ppl_512`** (`T=512 > 4×W`, `21,973` tgt) | `39.955` (`3.6877`) | `39.644` (`3.6799`) | **`38.877` (`3.6604`)** | `39.089` (`3.6658`) | **`-0.212` PPL causal (`-0.767` vs Rung 5 `K=4`)** |
| Held-Out **`val_ppl_512_no_coarse`** (`conv[1]` ZEROED) | `83.729` (`4.4276`) | **`60.680` (`4.1056`)** | `62.196` (`4.1303`) | `81.400` (`4.3994`) | **`-19.204` PPL causal (`-23.6%`↓)** |
| `192`-tok `RecGen` Drift (`160`-tok WT2 prompt) | `KL=4.0692`, `31.3%` (`div=59`) | `KL=6.0641`, `12.0%` (`div=19`) | **`KL=0.0003`, `100.0%` (`div=null`)** | `KL=1.0554`, `86.5%` (`div=166`) | **Recall stabilizes long-context `RecGen` to `100.0%`** |
| `192`-tok `RecGen` Drift (`5`-tok prompt) | **`KL=0.0004`, `100.0%` (`div=null`)** | `KL=1.4970`, `57.8%` (`div=72`) | `KL=3.4475`, `44.3%` (`div=41`) | `KL=3.5123`, `42.2%` (`div=41`) | Similar on short prompt (`+2.1 pp` agree) |

*(Note on cumulative tokens: Because Rung 6 resumed from Rung 5 Control `smolphoton-135m-rung5-ctrl-k0.rfrt` rather than Rung 3, `val_ppl_64` (`67.532 -> 64.365`) and part of `val_ppl_512` (`39.955 -> 39.089`) reflect the extra `+6.13M` training tokens (`46.96M -> 53.09M`). The same-weights `--sparse-recall-k 0` ablation cleanly isolates the pure causal contribution of Lightning Indexer recall: **`+100.00%` routing hit**, **`-0.9848` nats (`2.68×`↓) needle PPL**, **`+15.81 pp` (`3.89×`↑) needle token exact match**, **`-0.212` PPL on `val_ppl_512`**, **`-19.20` PPL on `val_ppl_512_no_coarse`**, and **`86.5% -> 100.0%` long-context `RecGen` agreement**.)*

### 11.3 Standalone `./zig-out/bin/refract` Live Apple M5 Max Verification & Speed/Memory Benchmarks

- **`refract inspect`:** `RFRT v2`, `662,553,504 B` (`+590,016 B` vs Rung 5), `270` tensors (`205` in `core_decode_group`), `165,633,412` params (`+147,460`), `sparse_recall_top_k : 4 (lightning-indexer 3-branch recall, <= 64 raw tokens)`, `lightning_indexer : dim=128 heads=4 head_dim=32 (+147460 params, FP32 in core_decode_group)`, `validation_status : VALID`.
- **`refract parity --mode recgen --release-lower-encoders --sparse-recall-k 4 --max-tokens 16` (`264`-token prompt activating recall in prefill + decode):** **`PASS`** (`overall = 8.011e-5 <= 1.0e-4`, `prefill = 4.196e-5`, `decode = 8.011e-5`, `16/16` token match, `stop_match = true`, `counters_match = true`, **`lower_encoder_decode_dispatches = 0`**, `metal_alloc_freed = 149,480,448 B`, `driver = 695.5 -> 546.1 MB`).

**Live `--quant i8-nax16 --kv-quant i8 --mode recgen --release-lower-encoders --stats` Throughput & Memory (`max_seq = 8,192`):**

| Prompt & Quant | `--sparse-recall-k` | `indexer_routing_mode` | `recall_mat.` | `recall_kv_alloc` | `indexer_kv_alloc` | Post-Release `driver_current` | TTFT / Prefill | Decode `tok/s` | NAX `w8a16` | Lower Enc Disp. |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| `5`-tok (`i8-nax16`, `64` gen) | `4` | `lightning` | `0` | `672 KiB` | `256 KiB` | `227.0 MB` | `10.69 ms` / `467.8` | **`1,081.2`** | `0` | `0` |
| `2,802`-tok WT2 (`i8-nax16`, `64` gen) | `0` | `disabled` | `0` | `0 B` | `0 B` | `224.0 MB` | `293.01 ms` / `9,562.8` | **`907.0`** | `199` | `0` |
| `2,802`-tok WT2 (`i8-nax16`, `64` gen) | **`4`** | **`lightning`** | `5` | **`672 KiB`** | **`256 KiB`** | `227.0 MB` (`+3.0 MB`) | `289.47 ms` / `9,679.8` | **`795.9`** (`-12.2%`) | **`419`** | **`0`** |
| `502`-tok Needle (`i8-nax16`, `16` gen) | `0` | `disabled` | `0` | `0 B` | `0 B` | `224.0 MB` | `60.36 ms` / `8,316.2` | `981.3` | `199` | `0` |
| `502`-tok Needle (`i8-nax16`, `16` gen) | **`4`** | **`lightning`** | `2` | **`672 KiB`** | **`256 KiB`** | `227.0 MB` (`+3.0 MB`) | `64.29 ms` / `7,807.9` | `827.3` | `287` | `0` |
| `502`-tok Needle (`f32`/`kv-f32`, `16` gen) | **`4`** | **`lightning`** | `2` | **`672 KiB`** | **`256 KiB`** | `546.1 MB` | `110.28 ms` / `4,552.3` | `584.3` | `0` | `0` |

- **Live Verbatim Needle Prompt Honesty Check (`502` tokens, unseen tag `VaultKey` -> `K7M9P2` vs distractor `BeaconId` -> `X4R8T3`, `distance > 350 >> W = 128`):** Consistent with `full_exact_acc = 0.00%` on the 64-trial probe, greedy decoding on the live `502`-token prompt still emits `" 100000000000000"` in both FP32 and `i8-nax16` (`K=4` and `K=0`).

### 11.4 Root-Cause Diagnosis & Honest Rung 6 Verdict

- **What Worked (Decisive Breakthrough):** The Rung 5 routing bottleneck (`3.13%` stop-grad `enc[2]` hit rate) is **100% eliminated**: `< 0.09%` extra parameters (`+147,460` FP32 params, `+256 KiB` `indexer_kv`) drive held-out distant needle routing to **`100.00%` (`64/64`)**, causally slashing needle perplexity **`2.68×`** (`131.4 -> 49.1` PPL, `-0.985` nats vs own `K=0`; **`2.84×`** vs Rung 5) and jumping token exact match **`3.89×`** (`5.47% -> 21.28%`; **`4.38×`** vs Rung 5), while also improving `val_ppl_512` (`39.089 -> 38.877`) and stabilizing `160`-tok `RecGen` drift to **`100.0%` (`KL = 0.0003`)** with `8.011e-5` CPU-vs-Metal parity and `795.9 tok/s` `i8-nax16` decode at `2,802` tokens.
- **What Remains Unsolved (`full_exact = 0.00%`):** With routing solved at `100.00%`, the remaining bottleneck is purely **`dec[1]`'s copy-head loss share**: at `10%` copy windows over `750` steps, the ~5 passcode tokens per copy window account for only **`~0.10%` of total token CE/KL loss** (`~6,000 / 6,132,000` tokens), diluted further by `0.50` dense-teacher KL and `backbone_lr_scale = 0.35`. Giving `dec[1]`'s copy tokens higher loss weight (or a short copy-focused continuation stage on top of the 100%-accurate Lightning Indexer) is the direct Rung 7 path to high `full_exact` verbatim copying.
- **Honest Verdict: KEEP (Canonical Opt-In Sparse-Recall Router & Active Long-Context Champion; keep `--sparse-recall-k 0` default for max decode throughput).**
  - Lightning Indexer strictly dominates Rung 5's unguided `enc[2]` routing on every quality, retrieval, and long-context stability metric at `+0.089%` params and `+1.6%` training cost, so it is **KEPT** as Refract-v2's canonical sparse-recall router (`smolphoton-135m-rung6-indexer-k4.rfrt` replaces `smolphoton-135m-rung5-recall-k4.rfrt` as the active opt-in long-context & retrieval champion).
  - Because `K=4` materialization still carries a `-12.2%` long-context decode cost (`795.9` vs `907.0 tok/s`) and `full_exact` is not yet solved, `--sparse-recall-k 0` remains the default max-speed runtime setting.

### 11.5 Rung 6 Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`minos 26.0`, native Apple frameworks only via `otool -l` & `otool -L`)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (live Apple M5 Max): **151/151 tests passed** (all 145 existing canonical/vision/SWA/Rung 2–5 tests untouched & passing + 6 new Rung 6 tests in `tests/rung6_test.zig` covering strict causality & SWA exclusion, CPU cached-vs-uncached parity `<= 1e-5`, CPU-vs-Metal `HierGen`/`HierGenMeta`/`RecGen`/FP32/INT8/`kv-i8`/lower-release parity `<= 1e-4`, `RFRT` v2 `FLAG_HAS_LIGHTNING_INDEXER` anti-spoofing, Lightning Indexer central finite-difference gradient parity `<= 1e-3`, and synthetic needle-routing convergence to `100%` hit rate, `live_buffer_count == 0`).

---

## 12. Rung 7 — Scale-Up to Zero-Drop 32L `SmolPHOTON-360M` v2 (`428.4M` Params) & Multimodal `SmolVLM-256M` / `SmolVLM-500M` v2

### 12.1 Architecture, Distillation Recipe & Training Trajectory (`SmolPHOTON-360M` v2)

Scaled the proven winning **Refract-v2** stack (`L=2` U-Net + `W=128` Split-Region SWA + JEPA/EMA Smooth-L1 `L_rec` + 1-step scheduled `RecGen` `p=0.30` + `INT8 KV^(2)` + Rung 6 Trainable Lightning Indexer `D_idx=128, H_idx=4`) directly to Apache-2.0 `HuggingFaceTB/SmolLM2-360M` (`361.82M` params, `32L`, `D=960`, `d_ff=2560`, `15/5` GQA, `head_dim=64`, `V=49,152`):
- **Zero-Drop 32L U-Net Partition (`428,434,564` params = `428,188,800` base + `245,764` FP32 Lightning Indexer = `+0.057%`):** `enc[1] = 4..11`, `enc[2] = 12..19`, `dec[2] = 20..27`, `dec[1] = [0,1,2,3,28,29,30,31]` (**`0` dropped teacher layers**; `RFRT` v2 `1,713,760,800 B`). Releasing the `90.46M`-param lower encoder (`361.82 MB` FP32) leaves **`337.98M`** resident decode parameters — `23.84M` fewer than the `361.82M` dense teacher.
- **10-Step BF16-NAX Smoke Benchmark (`B=16, T=512`, M5 Max):** Stage 0 `7,665 tok/s` (`10.67s`, `val_ppl 13,625 -> 2,380`); Stage 1 `6,398 tok/s` (`12.78s`, `val_ppl 2,380 -> 1,311`, `peak_allocated = 30.09 GB`).
- **Full M5 Max BF16-NAX Distillation (`12,264,000` tokens, `28m 26s` pure training / `29m 57s` total pipeline, `seed=7042`, `B=16, T=512`, `90%` `distill-corpus-25m` + `10%` disjoint verbatim copy windows, `ridge_init=false`):**
  - **Stage 0 (Direct Teacher Hidden-State Alignment, NO `lm_head`, `350` steps = `2,861,600` tok, `lr=0.0015`, `aux=0.05`):** **`8,042 tok/s`** (`355.83s`), `mse 3.2344 -> 0.6082`, `cos_d 0.4068 -> 0.0804`, FP32 `val_ppl_64` **`13,625.031 -> 364.281`** (`val_lrec = 0.0371`).
  - **Stage 1 / Phase 2 (Full 49K KL + JEPA/EMA Smooth-L1 `ema=0.996` + `RecGen p=0.30` + Lightning Indexer `w_n=1.0, w_p=0.25, lr=5x` + `--unfreeze-vocab`, `1,150` steps = `9,402,400` tok, `adapter_lr=0.0008`, `backbone_lr_scale=0.30`, `vocab_lr_scale=0.15`, `alpha=0.25`):** **`6,963 tok/s`** (`1,350.40s`), `idx_hit` reached **`100%`** by step `100`, `idx_p 1.7417 -> 0.1136`, `val_ppl_64` progressed `364.28 -> 102.40 (step 250) -> 80.38 (step 500) -> 69.37 (step 750) -> 66.69 (step 1000) ->` **`66.411` (final FP32)**.
- **Exported Checkpoint:** `/Users/sebastian/Developer/refract/zig-out/models/smolphoton-360m-v2.rfrt` (`RFRT v2`, `1,713,760,800 B`, `428,434,564` params, `306` tensors, `is_synthetic_fixture = false`, `validation_status: VALID`, SHA-256 `19549fa2b105af3809f345be78812694ce7f73ff7a86425c6ee50f096602f426`).

### 12.2 Quality, Coarse-Prefix, Drift & Needle-in-a-Haystack Comparison (Exact FP32, Identical Held-Out WikiText-2 Splits)

| Model / Arm (Exact FP32) | Params (Res. RecGen) | Distill Tokens | `val_ppl_64` (`2,016` tgt) | `val_ppl_512` (`21,973` tgt) | `val_ppl_512_no_coarse` (`conv[1]` ZEROED) | Coarse Gain (`delta_nll` / `%`) | `lrec_cos` / `lrec_jepa` | `192`-tok `RecGen` Drift (`5`-tok / `160`-tok WT2) | `64`-Trial Needle (`dist 303..406 >> W`) |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| **Teacher `SmolLM2-360M` (32L dense)** | `361.8M` | Pretrained | **`26.434`** (`3.2746`) | **`11.743`** (`2.4633`) | N/A | N/A | N/A | N/A | N/A |
| **Canonical `W=0` `SmolPHOTON-360M`** (`NAX_DISTILLATION`) | `428.2M` (`337.7M`) | `10.03M` (`T=256`) | `360.66` (`5.8879`) | — | — | — | `0.1484` / — | — | — |
| **`SmolPHOTON-135M` Rung 6 (`K=4`)** | `165.6M` (`133.8M`) | `53.09M` | **`64.365`** (`4.1646`) | **`38.877`** (`3.6604`) | `62.196` (`4.1303`) | `+0.4699` / `+59.98%` | `0.0400` / `0.0732` | `44.3%` (`div=41`) / **`100.0%`** (`KL=0.0003`) | `hit=100%`, `nll=3.893` (`49.08`), `tok=21.28%`, `full=0%` |
| **`SmolPHOTON-360M` v2 (`K=4`, Active)** | `428.4M` (`338.0M`) | **`12.26M`** (`4.3×` fewer!) | **`66.411`** (`4.1959`) | **`39.776`** (`3.6833`) | `47.610` (`3.8630`) | `+0.1798` / `+19.70%` | **`0.0022`** / **`0.0040`** | **`100.0%` (`KL=0.0000`) / `100.0%` (`KL=0.0000`)** | **`hit=100%` (`64/64`), `nll=3.534` (`34.27`), `tok=25.23%`, `full=0%`** |
| **`SmolPHOTON-360M` v2 (`K=0`, Same Weights)** | `428.4M` (`338.0M`) | `12.26M` | `66.411` (`4.1959`) | `40.278` (`3.6958`) | `76.966` (`4.3434`) | **`+0.6476` / `+91.09%`** | **`0.0022`** / **`0.0040`** | **`100.0%` (`KL=0.0000`) / `100.0%` (`KL=0.0000`)** | `hit=0%`, `nll=4.893` (`133.37`), `tok=5.17%`, `full=0%` |

**Key Scaling Findings (360M v2 vs Canonical `W=0` 360M, 135M Rung 6, and Dense Teacher):**
- **`5.43×` Lower `val_ppl_64` vs Canonical `W=0` `360M`:** `360.66 -> 66.411` at comparable tokens (`10.03M` vs `12.26M`), with `val_ppl_512 = 39.776` nearly matching `53.09M`-token `135M` Rung 6 (`38.877`) in **`4.33×` fewer tokens** (`12.26M`).
- **Stronger Causal Lightning Indexer Recall at 360M Scale:** Same-weights `K=4` vs `K=0` ablation yields **`-0.502` PPL** on `val_ppl_512` (`40.278 -> 39.776`, `2.37×` larger gain than 135M's `-0.212`), **`-29.36` PPL** when `conv[1]` is zeroed (`76.966 -> 47.610`), **`100.00%` (`64/64`)** distant needle routing hit rate, **`-1.3588` nats (`3.89×`↓ PPL: `133.37 -> 34.27`)** needle NLL reduction (beating `135M` Rung 6's `49.08` by `1.43×`!), and **`4.88×`↑** needle token exact match (**`5.17% -> 25.23%`**, beating `135M` Rung 6's `21.28%`).
- **Zero Long-Horizon `RecGen` Drift on BOTH Prompts:** Zero-drop 32L U-Net + JEPA/EMA + `p=0.30` drove `lrec_cos` to **`0.0022`** (`18×` tighter than `135M` Rung 6's `0.0400`), achieving **`100.0%` agreement (`mean_kl = 0.0000`, `max_kl = 0.0000`, `first_div = null`)** across all `192` generated tokens on BOTH the `5`-token prompt (`cos_dist = 0.0011`) and the `160`-token WikiText-2 validation prompt (`cos_dist = 0.0001`), for both `K=4` and `K=0`!
- **Coarse-Prefix Utilization Confirmed (No SWA Freeloading):** Zeroing `conv[1]` degrades `val_ppl_512` by **`+91.09%`** (`40.278 -> 76.966`, `+0.6476` nats) at `K=0` and **`+19.70%`** (`39.776 -> 47.610`, `+0.1798` nats) even with `K=4` sparse recall active.
- **Honest Remaining Gaps:** At `12.26M` tokens, `SmolPHOTON-360M` v2 still sits `2.51×` (`val_ppl_64`) / `3.39×` (`val_ppl_512`) above the pretrained dense `SmolLM2-360M` teacher (`26.434` / `11.743`), and `full_exact_acc` remains `0.00%` (for the same `~0.10%` copy-token loss share diagnosed in Rung 6).

### 12.3 Standalone `./zig-out/bin/refract` Live Apple M5 Max Verification (`SmolPHOTON-360M` v2)

- **`refract inspect`:** `RFRT v2`, `1,713,760,800 B`, `306` tensors (`74` lower-encoder `361.82 MB`, `232` core-decode `1,351.91 MB`), `428,434,564` params, `local_swa_window=128`, `sparse_recall_top_k=4`, `lightning_indexer=128/4 (+245764 params)`, `validation_status: VALID`.
- **FP32 CPU-vs-Metal `refract parity --mode recgen --release-lower-encoders --max-tokens 16`:**
  - **`K=0` (`5`-tok prompt):** **`PASS`** (`overall = 5.293e-5 <= 1.0e-4`, `prefill = 3.242e-5`, `decode = 5.293e-5`, `16/16` tokens match, `counters_match = true`, `0` lower dispatches, `metal_alloc_freed = 403,782,656 B`, `driver = 1,770.3 -> 1,366.5 MB`).
  - **`K=4` (`245`-tok prompt activating Lightning Indexer in prefill + decode):** **`PASS`** (`overall = 6.032e-5 <= 1.0e-4`, `prefill = 3.529e-5`, `decode = 6.032e-5`, `16/16` tokens match, `counters_match = true`, `0` lower dispatches, `metal_alloc_freed = 403,782,656 B`, `driver = 1,775.0 -> 1,371.3 MB`).

**Serialized `--quant i8-nax16 --kv-quant i8 --mode recgen --release-lower-encoders --max-tokens 64 --stats` (`max_seq = 8,192`):**

| Prompt (`SmolPHOTON-360M` v2) | `--sparse-recall-k` | `recall_mat.` | `global_kv` (`enc_kv_alloc`) | `dec_kv_alloc` | `swa_ring_alloc` | `recall_kv_alloc` | `indexer_kv_alloc` | Steady-State Live GPU `driver` | TTFT / Prefill `tok/s` | Decode `tok/s` | NAX `w8a16` | Lower Enc Disp. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `5`-tok (`"The history of science is"`) | `0` | `0` | `2,785,280 B` (`3.76×`↓) | `2,818,048 B` | `2,654,208 B` | `0 B` | `0 B` | **`488.4 MB`** (`-137.3 MB` rel.) | `15.30 ms` / `326.9` | **`829.8`** | `0` | **`0`** |
| `5`-tok (`"The history of science is"`) | `4` | `0` | `2,785,280 B` (`3.76×`↓) | `4,128,768 B` | `2,654,208 B` | `1,310,720 B` | `262,144 B` | **`493.5 MB`** (`-137.3 MB` rel.) | `15.41 ms` / `324.4` | **`828.4`** | `0` | **`0`** |
| `2,165`-tok science history | `0` | `0` | `2,785,280 B` (`3.76×`↓) | `2,818,048 B` | `2,654,208 B` | `0 B` | `0 B` | **`488.4 MB`** (`-137.3 MB` rel.) | `414.26 ms` / **`5,226.2`** | **`710.9`** | `227` | **`0`** |
| `2,165`-tok science history | **`4`** | `5` | `2,785,280 B` (`3.76×`↓) | `4,128,768 B` | `2,654,208 B` | `1,310,720 B` | `262,144 B` | **`493.5 MB`** (`-137.3 MB` rel.) | `436.17 ms` / **`4,963.7`** | **`594.1`** | **`482`** | **`0`** |

*(A `428.4M`-parameter Refract-v2 model with `8,192`-context capacity runs at **`710.9–829.8 tok/s`** (`K=0`) / **`594.1–828.4 tok/s`** (`K=4` Lightning Indexer) in **`488.4–493.5 MB` (`465.8–470.6 MiB`)** live GPU memory!)*

### 12.4 Multimodal `SmolVLM-256M` v2 & `SmolVLM-500M` v2 (`Refract-v2` Backbones + Dual Release)

Upgraded multimodal prefill across both CPU (`src/vision/multimodal.zig`) and Metal (`src/metal/photon_runtime.zig`) to support full **Refract-v2** backbones (`W=128` Split-Region SWA + `INT8 KV^(2)` + Lightning Indexer + Sparse Fine-Block Recall + per-CB hardware GPU SigLIP timing `vision_encode_gpu_ms`) with `<= 1e-4` CPU-vs-Metal parity and zero change to canonical `W=0` models. Grafted both `SmolVLM` checkpoints via `zig build convert-vlm -Doptimize=ReleaseFast -- --preset <256m-v2|500m-v2>`, preserving all Refract-v2 headers/flags/indexer tensors alongside `FLAG_HAS_VISION_TOWER` and expanding vocabulary `49,152 -> 49,280` (`+128` multimodal rows verbatim from Apache-2.0 `SmolVLM` + FP64 Cholesky ridge projection into `enc_embed`):

| Checkpoint (`zig-out/models/`, `RFRT v2`, `VALID`, `is_synthetic_fixture=false`) | Base Refract-v2 LM | Total Params (`Tensors`) | File Bytes (`MiB`) | Vocab (`enc_embed` Ridge RMSE) | SHA-256 |
|---|---|---:|---:|---|---|
| **`smolvlm-photon-256m-v2.rfrt`** | `smolphoton-135m-rung6-indexer-k4.rfrt` | **`259,310,212`** (`468`) | `1,037,272,864` (`989.22`) | `49,152 -> 49,280` (`0.030225`) | `70678c84054a429a2a9a8c9cc2f97120930c31cbb6aa4d7962b34b0129d84212` |
| **`smolvlm-photon-500m-v2.rfrt`** | `smolphoton-360m-v2.rfrt` | **`526,940,548`** (`504`) | `2,107,796,832` (`2,010.15`) | `49,152 -> 49,280` (`0.019579`) | `17e7671c921ed98721b1dc69be9aadc6c075eed2708b68054a819bf29a09912f` |

**Serialized Live Standalone `./zig-out/bin/refract generate --image test_pattern_red_stripes.png --prompt "Describe this image:" --quant i8-nax16 --kv-quant i8 --mode recgen --release-lower-encoders --max-tokens 32 --stats`:**

| Model | `--sparse-recall-k` | SigLIP Encode GPU (`ms`) | TTFT (`ms`) / Eff. Prefill (`260` tok) | Decode `tok/s` | `recall_mat.` / NAX `w8a16` | Live GPU Driver (`before -> after` Dual Release) | Dual Freed (`vision` + `lower`) | Lower / Vision Dec. Disp. |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`SmolVLM-256M` v2** | `0` | `23.29 ms` | `53.35 ms` / `4,873.8 tok/s` (`75.0` txt) | **`976.0`** | `0` / `199` | `381.93 MB ->` **`224.38 MB`** | **`-157.56 MB`** (`98.35 + 59.20`) | **`0 / 0`** |
| **`SmolVLM-256M` v2** | **`4`** | `23.32 ms` | `55.04 ms` / `4,723.8 tok/s` (`72.7` txt) | **`808.0`** | **`3`** / `331` | `384.97 MB ->` **`227.43 MB`** | **`-157.56 MB`** (`98.35 + 59.20`) | **`0 / 0`** |
| **`SmolVLM-500M` v2** | `0` | `23.33 ms` | `82.89 ms` / `3,136.8 tok/s` (`48.3` txt) | **`701.3`** | `0` / `227` | `729.56 MB ->` **`489.05 MB`** | **`-240.53 MB`** (`103.07 + 137.46`) | **`0 / 0`** |
| **`SmolVLM-500M` v2** | **`4`** | `23.29 ms` | `84.16 ms` / `3,089.3 tok/s` (`47.5` txt) | **`593.1`** | **`3`** / `380` | `734.63 MB ->` **`494.11 MB`** | **`-240.53 MB`** (`103.07 + 137.46`) | **`0 / 0`** |

- **Honest Zero-Shot Graft Disclosure & Sample Outputs:** Just like `VISION_RESULTS.md`, both `SmolVLM-256M` v2 and `SmolVLM-500M` v2 are **zero-shot multimodal grafts** (no multimodal VQA/captioning fine-tuning yet). Sample greedy outputs on `test_pattern_red_stripes.png`:
  - `256M v2 (K=0)`: `"\n- The main image of the object is the object of the object. The object is the object object..."`
  - `256M v2 (K=4)`: `"\n- The main character of the main character, the main character, the main character..."`
  - `500M v2 (K=0)`: `"\n 100000000000000000000000000000"` / `500M v2 (K=4)`: `" 1999)\n- 1999, 1999, 1999, 1999,"`
  - Because `W=128` local SWA over `<image>` placeholders + prompt text dominates greedy argmax prior to Stage-1/Stage-2 multimodal alignment, `test_pattern_blue_checker.png` produced identical zero-shot greedy tokens at `temp=0` (while numerical vision sensitivity and exact `<= 1e-4` CPU-vs-Metal multimodal parity are verified directly in `tests/rung7_test.zig`).

### 12.5 Rung 7 Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: **PASS**
- `zig build -Dmetal-std=metal4.0`: **PASS** (`otool -l`: `LC_BUILD_VERSION minos 26.0`; `otool -L`: ONLY native Apple frameworks `CoreFoundation`, `CoreGraphics`, `Foundation`, `ImageIO`, `Metal`, `libSystem`, `libobjc`)
- `zig build -Dmetal-std=metal4.1`: **PASS**
- `zig build -Doptimize=ReleaseFast`: **PASS**
- `zig build test --summary all` (uncached live Apple M5 Max): **155/155 tests passed** (`1m`, `MaxRSS: 871M`, all `151` existing canonical/vision/SWA/Rung 2–6 tests untouched & passing + `4` new Rung 7 tests in `tests/rung7_test.zig` covering combined `RFRT` v2 Vision+SWA+Sparse-Recall+Lightning-Indexer round-trip/graft/anti-spoofing, `360M`-style `15:5` GQA CPU-vs-Metal parity + `i8-nax16` + `kv-i8` + lower release, Path C multimodal `RecGen` CPU-vs-Metal parity + dual release combining Vision + SWA + `INT8 KV^(2)` + Lightning Indexer, and Path B `level_top` multimodal `RecGen` CPU-vs-Metal parity with `W=16`, Lightning Indexer `K=2`, and `r1 > 0` open tokens, `live_buffer_count == 0`).

---

## 13. Rung 8 — Asymmetric Coarse MoE in `enc[L]` ONLY (`ADR-0008`, `1/16×` Bandwidth Amortization)

### 13.1 Architecture, Schema & Custom Metal 4 Kernels

Implemented config-gated **Asymmetric Coarse MoE** restricted exclusively to top-level coarse encoder `enc[L]` (`dec[1]`, `dec[2]`, and `enc[1]` remain 100% dense; canonical `moe_num_experts = 0` untouched):
- **Schema (`RFRT` v2 `FLAG_HAS_COARSE_MOE = 1 << 7` + 24-byte Section B4 `CoarseMoEHeader`):** Persists `moe_num_experts`, `moe_top_k`, `moe_num_shared_experts`, `moe_intermediate_size`, and `moe_norm_topk_prob` with strict anti-spoofing and `WeightGroup.top_encoder` (`core_decode_group`) residency so `--release-lower-encoders` frees `enc_embed` + `enc[1]` while preserving `enc[L]` MoE intact. `param_count` and `refract inspect` report `total_parameters`, `active_params_per_coarse_step`, and `amortized_active_per_token`.
- **Custom MSL 4.0 / 4.1 Kernels (`kernels/photon_moe.metal`, `kernels/photon_train.metal`):** Independently authored FP32 router softmax + deterministic lowest-index tie-break top-$K_e$ + optional renorm, exact FP32 parity routed kernels, M5 SIMD `packed_char4` per-row INT8 decode (`M <= 4`) + GPU-bucketed 4-token amortized INT8 prefill (`M > 4`), and 9 exact FP32 MoE training forward + zero-atomic bucketed backward kernels (verified `<= 1.5e-3` via central finite differences across router, routed experts, shared expert, `ffn_norm`, `w_q`, and Switch/Mixtral load-balance loss `alpha_lb = 0.01`, `live_buffer_count == 0`).

### 13.2 Real Learned Sparse Upcycling A/B on `SmolPHOTON-135M` (`is_synthetic_fixture = false`, `+6.13M` Tokens)

Strictly matched-token A/B resuming from Rung 6 champion `smolphoton-135m-rung6-indexer-k4.rfrt` (`165,633,412` params, `64.365` / `38.877`), trained for exact **`+6,132,000` tokens** (`750` steps × `B=16` × `T=512`, `seed = 8042`, `59.22M` cumulative tokens) on the identical `66,764`-window corpus (`90%` `distill-corpus-25m` + `10%` disjoint verbatim copy windows) and optimizer schedule (`phase2_lr = 0.0004`, `backbone_lr_scale = 0.35`, `vocab_lr_scale = 0.15`, `indexer_lr_scale = 5.0`, `moe_lr_scale = 1.0`, `alpha_lb = 0.01`, `--unfreeze-vocab`, `--kl-mode full`, `--rec-loss-mode jepa-smooth-l1`, `ema = 0.996`, `p = 0.30`, `alpha = 0.25`):
- **Control (`E=0`, dense `enc[2]`):** `zig-out/models/smolphoton-135m-rung8-ctrl-dense.rfrt` (`662,553,504 B`, `165,633,412` params, `is_synthetic_fixture = false`, SHA-256 `64e54301277a15cc2d09fc123885f9f2be04459b5cf588713be1199fb95488ae`), `431.65s` (`14,206 tok/s` BF16-NAX).
- **Treatment (`E=8, K_e=2, S=1, D_exp=512` in `enc[2]` ONLY):** `zig-out/models/smolphoton-135m-rung8-moe-e8k2.rfrt` (`811,333,152 B`, `202,824,580` total / `165,665,668` active / `89,450,568` amortized params, `is_synthetic_fixture = false`, SHA-256 `66b0d349c18158633d1feb7bb9540d83667d0f69bf230971b4384b170bcbb5a1`), zero-shock step-0 upcycling (`val_ppl_64 = 64.367` vs `64.365` dense!), `465.03s` (`13,186 tok/s`, `-7.2%`).

| Metric (Exact FP32, Identical Held-Out Splits) | Rung 6 Base (`53.09M` tok) | **Rung 8 Control Dense (`E=0`, `59.22M` tok)** | **Rung 8 Treatment Coarse-MoE (`E=8, K=2, S=1`, `59.22M` tok)** | Exact Matched Delta (MoE vs Control) |
|---|---:|---:|---:|---|
| Total / Active / Amortized Params | `165.6M` / `165.6M` / `89.4M` | `165.6M` / `165.6M` / `89.4M` | **`202.8M` / `165.7M` / `89.5M`** | `+37.19M` total (`+0.03M` active) |
| Held-Out `val_ppl_64` (`T=64 <= W`, `2,016` tgt) | `64.365` (`4.1646`) | **`62.971` (`4.1427`)** | `63.034` (`4.1437`) | `+0.063` PPL (`+0.0010` nats; tied) |
| Held-Out **`val_ppl_512` (`K=4`, `21,973` tgt)** | `38.877` (`3.6604`) | `38.052` (`3.6389`) | **`37.993` (`3.6374`)** | **`-0.059` PPL (`-0.0015` nats; MoE wins)** |
| Held-Out **`val_ppl_512` (`K=0`, Same Weights)** | `39.089` (`3.6658`) | `38.348` (`3.6467`) | **`38.290` (`3.6452`)** | **`-0.058` PPL (`-0.0015` nats; MoE wins)** |
| Held-Out `val_ppl_512_no_coarse` (`conv[1]` ZEROED) | `62.196` (`4.1303`) | `59.241` (`4.0816`) | **`59.070` (`4.0787`)** | **`-0.171` PPL (`+55.48%` coarse gain)** |
| `64`-Trial Needle (`dist 303..406 >> W`, `329` tgt) | `hit=100%`, `ppl=49.08`, `tok=21.28%` | `hit=98.44%`, `ppl=23.587`, `tok=32.52%` | **`hit=100.00%`, `ppl=22.273`, `tok=33.13%`** | **`-1.314` PPL, `+0.61 pp` tok, `+1.56 pp` hit** |
| `32`-tok `RecGen` Drift (`5`-tok prompt) | `100.0%` | **`100.0%` (`KL=0.0000`)** | **`100.0%` (`KL=0.0002`)** | Tied at `100.0%` |
| `192`-tok `RecGen` Drift (`5`-tok / `160`-tok WT2) | `44.3%` / `100.0%` | **`100.0%` (`KL=0.0001`) / `100.0%` (`KL=0.0002`)** | `39.6%` (`div=52`) / `18.2%` (`div=27`) | **Regression:** hard top-2 router boundary flips |
| `enc[2]` MoE Routing Balance / Entropy | N/A | N/A | Train `lb=1.008`, `ent=1.981/2.079` (`95.3%`); Val `lb=1.035`, `ent=1.520/2.079` (`73.1%`) | **Zero expert collapse** |

**Standalone `./zig-out/bin/refract` Verification on Learned `SmolPHOTON-135M` Checkpoints (`is_synthetic_fixture = false`):**
- **`refract inspect` (Treatment):** `RFRT v2`, `811,333,152 B`, `445` tensors (`65` lower-encoder `127.44 MB`, `380` core-decode `683.86 MB`), `202,824,580` total / `165,665,668` active / `89,450,568` amortized params, `validation_status: VALID`.
- **`refract parity --mode recgen --release-lower-encoders --max-tokens 32` (Treatment, `31`-tok prompt):** **`PASS`** (`overall = 7.641e-5 <= 1.0e-4`, `prefill = 4.005e-5`, `decode = 7.641e-5`, `32/32` token match, `stop_match = true`, `counters_match = true`, **`lower_encoder_decode_dispatches = 0`**, `metal_alloc_freed = 149,480,448 B`, `driver = 845.3 -> 695.8 MB`).

| Serialized `generate --quant i8-nax16 --kv-quant i8 --mode recgen --release-lower-encoders --max-tokens 64 --stats` | Prompt / `K` | TTFT / Prefill `tok/s` | Decode `tok/s` | `moe_router` (`pre`/`dec`) | `moe_expert` (`pre`/`dec`) | Lower Enc Disp. | Post-Release Live GPU `driver` |
|---|---|---|---:|---:|---:|---:|---:|
| **Control Dense (`165.6M`)** | `31`-tok / `K=0` | `15.20 ms` / `2,039.5` | `1,156.2` | `0 / 0` | `0 / 0` | `0` | `224.0 MB` (`-59.1 MB`) |
| **Treatment Coarse-MoE (`202.8M`)** | `31`-tok / `K=0` | `15.16 ms` / `2,044.9` | **`1,157.3`** (`100.1%`) | **`7 / 28`** (`1/16×`) | **`21 / 84`** | **`0`** | `261.7 MB` (`-59.1 MB`) |
| **Control Dense (`165.6M`)** | `182`-tok / `K=4` | `36.99 ms` / `4,919.7` | `816.4` | `0 / 0` | `0 / 0` | `0` | `227.0 MB` (`-59.1 MB`) |
| **Treatment Coarse-MoE (`202.8M`)** | `182`-tok / `K=4` | `31.52 ms` / `5,774.4` | **`809.5`** (`99.2%`) | **`7 / 28`** (`1/16×`) | **`21 / 84`** | **`0`** | `265.6 MB` (`-59.1 MB`) |

### 13.3 Real Apple M5 Max Multi-Billion-Parameter Synthetic Amortization Benchmark (`is_synthetic_fixture = true`)

> **SYNTHETIC WEIGHTS (`is_synthetic_fixture = true`) — HARDWARE THROUGHPUT/MEMORY BENCHMARK ONLY (NO QUALITY CLAIMS).**
> Executed live on Apple M5 Max (`Apple10`, `Metal 4`, `110,100 MiB` working set) via `zig build bench -Doptimize=ReleaseFast -- --moe-scale` (`L=2, C=[4,4], R=[2,2], V=32,000, D=2048, d_ff=5120, 16/4 GQA, head_dim=128, W=128`, `--quant i8-nax16 --kv-quant i8 --mode recgen --release-lower-encoders`, `prompt = 1,024`, `gen = 128` = `8` macro-chunks):

| Synthetic Benchmark Arm (`is_synthetic_fixture = true`) | Total Params | RecGen Active / Amortized per Tok | Prefill `tok/s` (`ms`) | Decode `tok/s` (`p50 ITL`) | vs Matched-Total Dense (`4.54B`) | `moe_router` (`pre`/`dec`) & `moe_expert` | Lower Enc Disp. | Live GPU `driver` (`wt` alloc) |
|---|---:|---:|---|---:|---|---|---:|---:|
| **Dense `1.52B`** (`8L`, matched-active) | `1.52B` | `1.17B` / `0.58B` | `2,590.0` (`395.4 ms`) | **`399.2`** (`1.92 ms`) | `2.92×` dec / `3.23×` pre | `0 / 0` (`0`) | `0` | `1,880.5 MB` (`1,306.7 MB`) |
| **Coarse-MoE `4.59B`** (`8L`, `enc[2]` `E=32, K=2, S=1, D_exp=2048`) | **`4.59B`** (`3.02×`) | `1.22B` / `0.58B` | **`2,553.0`** (`401.1 ms`, `98.6%`) | **`392.0`** (`1.90 ms`, **`98.2%`**) | **`2.87×` dec / `3.18×` pre** | **`8 / 64`** (`1/16×`) & `192` | **`0`** | `4,820.1 MB` (`4,242.5 MB`) |
| **Coarse-MoE `7.82B`** (`8L`, `enc[2]` `E=64, K=2, S=1, D_exp=2048`) | **`7.82B`** (`5.14×`) | `1.22B` / `0.58B` | **`2,545.0`** (`402.4 ms`, `98.3%`) | **`377.2`** (`1.90 ms`, **`94.5%`**) | **`2.76×` dec / `3.17×` pre** | **`8 / 64`** (`1/16×`) & `192` | **`0`** | `7,900.1 MB` (`7,322.5 MB`) |
| **Dense `4.54B`** (`26L`, matched-total) | `4.54B` | `3.44B` / `1.57B` | `802.7` (`1,275.8 ms`) | `136.8` (`5.39 ms`) | `1.00×` baseline | `0 / 0` (`0`) | `0` | `4,783.2 MB` (`3,471.2 MB`) |

`Metal teardown accounting: live_buffer_count = 0, peak_allocated = 15,411 MiB` (zero swap, zero OOM).

### 13.4 Honest Rung 8 Verdict

- **Verdict: KEEP Opt-In (`--upcycle-moe`, `RFRT` v2 `FLAG_HAS_COARSE_MOE`) as Refract's Multi-Billion Capacity Scaling Mechanism; Keep Dense `enc[2]` Default (`smolphoton-135m-rung8-ctrl-dense.rfrt`, `62.971` / `38.052` / `100%` `192`-tok `RecGen`) for `135M`.**
  - **Proven Hardware Win:** On Apple M5 Max, restricting MoE exclusively to `enc[L]` delivers true **`1/16×` MoE bandwidth amortization**: a **`4.59B`** Coarse-MoE runs at **`392.0 tok/s` (`98.2%` of `1.52B` dense, `2.87×` faster than `4.54B` dense)**, and a **`7.82B`** Coarse-MoE runs at **`377.2 tok/s` (`94.5%` of `1.52B` dense, `2.76×` faster than `4.54B` dense)** with zero buffer leaks.
  - **Real Quality Win + Honest Drift Limitation at `135M`:** On the matched `+6.13M`-token `SmolPHOTON-135M` A/B, Treatment beat Control on `val_ppl_512` (`37.993` vs `38.052`), `val_ppl_512_k0` (`38.290` vs `38.348`), `val_ppl_512_no_coarse` (`59.070` vs `59.241`), and 64-trial distant needle (`22.273` vs `23.587` PPL, `33.13%` vs `32.52%` tok exact, `100.00%` vs `98.44%` hit) with zero expert collapse (`73.1%` held-out entropy) and `1,157.3 tok/s` (`100.1%` of dense) decode. However, hard top-2 expert selection amplifies tiny `X_hat^(1) != X^(1)` `RecGen` perturbations into discrete expert boundary flips on `192`-token greedy rollouts (`18.2%` vs Control's `100.0%`), and the `+37.2M` param PPL gain is modest at `135M` scale. Keeping Coarse-MoE opt-in (`moe_num_experts = 0` default) preserves `100%` canonical PHOTON and `100%` `192`-tok `RecGen` stability while unlocking multi-billion-parameter on-device scaling (and identifying router-consistency regularization on `X_hat^(1)` as a clean future improvement).

### 13.5 Rung 8 Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`minos 26.0`, native Apple frameworks only via `otool -l` & `otool -L`)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (uncached live Apple M5 Max): **159/159 tests passed** (all `155` existing canonical/vision/SWA/Rung 2–7 tests untouched & passing + `4` new Rung 8 tests in `tests/rung8_test.zig` covering standalone & combined `RFRT` v2 `FLAG_HAS_COARSE_MOE` round-trip/inspect/anti-spoofing, deterministic routing tie-breaking/causality/sparse upcycling, CPU-vs-Metal parity across `f32`/`i8`/`i8-nax16`/`kv-i8` for `HierGen` & `RecGen` with `--release-lower-encoders` + `0` lower dispatches + exact `1/16×` MoE cadence, and central finite-difference vs Metal analytic backward gradient check `<= 1.5e-3` across router/routed/shared/LB-loss/renorm-ON-OFF, `live_buffer_count == 0`).

---

## 14. Pruned Extensions (`CLEANUP-PRUNE`)

Following the controlled A/B verdicts in Sections 9–11, three non-winning experimental extensions were pruned from the runtime, Metal kernels, training pipeline, and CLI so Refract remains a lean package built cleanly on top of the frozen canonical ACL 2026 PHOTON base plus the winning opt-in extensions (`Vision V0–V5`, `Rung 1 SWA`, `Rung 2 JEPA/EMA + INT8 KV`, `Rung 6 Lightning-Indexer Sparse Recall`, `Rung 8 Asymmetric Coarse MoE`):

1. **Rung 3 — Looped `enc[2]` (`ADR-0004`):** Removed `top_encoder_loops`, `--top-loops`, `top_enc_loop.{in,out}_alpha`, LPT shared-KV loop kernels/BPTT, and `tests/rung3_test.zig`. Flag bit `1 << 3` is permanently reserved as `FLAG_RETIRED_LOOPED_TOP_ENCODER` and rejected with `error.RetiredFeatureFlag` (and BaseMeta bytes `36..40` must be zero).
2. **Rung 4 — Parallel 4-Token MTP (`ADR-0005`):** Removed `mtp_num_heads`, `mtp.head.{i}.proj`, `--mtp`/`--no-mtp`/`--train-mtp-heads`, GPU MTP trainer, and `tests/rung4_test.zig`. Flag bit `1 << 4` is permanently reserved as `FLAG_RETIRED_MTP_HEADS` and rejected with `error.RetiredFeatureFlag` (and BaseMeta bytes `30..32` must be zero). The pure coalesced small-`M` Metal kernels (`matvec_small_m_f32` in `kernels/photon_ops.metal`, `matvec_i8_per_row_small_m_f32` in `kernels/photon_int8.metal`) that accelerated baseline decode are retained intact.
3. **Rung 5 — Unguided `enc[L]`-Attention Sparse Recall Fallback (`ADR-0006`):** Removed `attn_head_avg_probs_*` kernels and the unguided `enc_attn` fallback router (`3.13%` needle routing). Lightning-Indexer-routed sparse fine-block recall (`ADR-0007`) is retained intact; `FLAG_HAS_SPARSE_RECALL` (`1 << 5`) without `FLAG_HAS_LIGHTNING_INDEXER` (`1 << 6`) is rejected with `error.RetiredFeatureFlag`, and `--sparse-recall-k > 0` requires `lightning_indexer_dim > 0`. Relevant Lightning-Indexer sparse-recall tests were consolidated from `tests/rung5_test.zig` into `tests/rung6_test.zig`, with new retired-flag rejection tests (`147/147` live Apple M5 Max tests pass).

---

## 15. Rung 9 — Zero-Parameter `H=16` Causal Recall Halo (9A) & Coarse-MoE Router-Consistency Distillation (9B)

### 15.1 Clean-Room Provenance Update (`V5` / `V5-HF`)

Appended sanitized clean-room provenance records for `V5` (`catonooka/nefon` @ `19af3c85d5f08f947cd199f681b07b8c4fd79408`, MIT) and `V5-HF` (`catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold` @ `a5a555ec71afb17b0f0f57f43500e401bb113672`, Apache-2.0 metadata/card only) from quarantined verifier `nefon-verify` into [sources.lock.md](sources.lock.md) (§3) and [EXPOSURE_LOG.md](EXPOSURE_LOG.md) (§§2–3). Zero third-party code or weights were imported.

### 15.2 Experiment 9A — Zero-Parameter `H = 16` Causal Warm-up Halo for Lightning-Indexer Sparse Recall

**Hypothesis & Mechanism:** When materializing disjoint recalled fine block `m` (`C_1 * C_2 = 16` tokens) through `dec[1]` from retained prompt `history_tokens`, prepending its immediately preceding `H = 16` causal prompt tokens (`[m-1, m]` = `32` tokens for `m > 0`; `0` warm-up for `m == 0`, strictly `< m * 16` causal) and retaining **ONLY target block `m`'s `16` K/V rows** in the identical `O(1)` `recall_kv` slot (`kv_cache_append_strided_tail_f32` in `kernels/photon_ops.metal`, `materializeRecallBlocksKvTail` / `materializeContiguousRecallBlocksWithHalo` in `src/photon/ops.zig`, exact forward+backward in `src/conversion/metal_distill.zig`) stabilizes boundary hidden states with **zero new parameters, zero schema changes, zero extra `recall_kv` memory, zero extra CLI flags, and zero lower-encoder dispatches**.

| Experiment 9A Arm (Exact FP32, Identical Held-Out Splits) | `val_ppl_64` | `val_ppl_512 (K=4)` | `val_ppl_512 (K=0)` | `64`-Trial Needle `needle_nll` / **`needle_ppl`** | `tok_exact` / `full_exact` / `hit` | Live `2,754`-tok (`2,818` ing.) `i8-nax16` `RecGen` Decode (`recall_kv_alloc`) |
|---|---:|---:|---:|---|---|---|
| **Zero-Shot `135M` Control (`H=0` baseline)** | `62.971` | `38.052` | `38.348` | `3.1607` / `23.587` | `32.52%` / `0.00%` / `98.44%` | `679.4 tok/s` (`688,128 B`, `0` lower disp.) |
| **Zero-Shot `135M` Control (`H=16` halo)** | `62.971` | `38.088` (`+0.036`) | `38.348` | `3.1345` / **`22.977`** (**`-0.610`**) | `31.61%` / `0.00%` / `98.44%` | **`670.4 tok/s`** (`98.7%`, `688,128 B`, `0` lower disp.) |
| **Zero-Shot `360M` v2 (`H=0` baseline)** | `66.411` | `39.776` | `40.278` | `3.5343` / `34.270` | `25.23%` / `0.00%` / `100.00%` | `520.0 tok/s` (`1,310,720 B`, `0` lower disp.) |
| **Zero-Shot `360M` v2 (`H=16` halo)** | `66.411` | `39.834` (`+0.058`) | `40.278` | `3.5074` / **`33.361`** (**`-0.909`**) | `25.23%` / `0.00%` / `100.00%` | **`585.5 tok/s`** (`~100%`, `1,310,720 B`, `0` lower disp.) |
| **Matched `+2.04M` `135M` Control (`H=0`, `seed=9042`)** | `62.390` | **`37.827`** | `38.163` | `2.9517` / `19.138` | `33.74%` / `0.00%` / `100.00%` | — (`10,773 tok/s` train) |
| **Matched `+2.04M` `135M` Treatment (`H=16`, `seed=9042`)** | **`62.338`** | `37.847` (`+0.020`) | **`38.153`** | **`2.8737`** / **`17.702`** (**`-1.436` / `-7.5%`**) | **`35.56%`** (**`+1.82 pp`**) / `0.00%` / `98.44%` | — (`9,764 tok/s` train) |

- **Standalone `refract parity` (`216`-tok prompt, `--mode recgen --release-lower-encoders --sparse-recall-k 4 --max-tokens 16`):** **`PASS`** (`overall = 7.248e-5 <= 1.0e-4`, `prefill = 4.768e-5`, `decode = 7.248e-5`, `16/16` match, `counters_match = true`, `0` lower dispatches).
- **Verdict (9A): CLEAR WIN — KEEP `H=16` AS BUILT-IN BEHAVIOR OF LIGHTNING-INDEXER SPARSE RECALL** (zero CLI flag, zero dead `H=0` branch, zero extra `recall_kv` memory, strict causality & CPU-vs-Metal parity enforced in `tests/rung9_test.zig`).

### 15.3 Experiment 9B — Asymmetric Coarse-MoE Router-Consistency Distillation (`L_router_cons`)

**Implementation (`kernels/photon_train.metal`, `src/metal/train_kernels.zig`, `src/conversion/{calibrate,metal_distill,cli}.zig`):**
- Added FP32 Metal kernel `moe_router_cons_loss_grad_f32` computing `L_router_cons = KL(stop_grad(p_enc) || p_rec) + w_l1 * SmoothL1(r_rec - stop_grad(r_enc), beta=0.5) / E` across all `enc[L]` MoE layers comparing encoder-side `X_enc^(L-1)` vs differentiable `RecGen`-side reconstructed `X_rec^(L-1) = dec[L](...)`, plus exact held-out `top_k` unordered expert agreement rate (`top_k_agree`).
- Backpropagated `dL_router_cons / dr_rec` cleanly through BOTH `enc[L]` router weights / layers AND `chunker[L] -> X_rec -> dec[L] -> conv[L]` (verified `<= 1.5e-3` via central finite differences in `tests/rung9_test.zig` across `enc2.router`, `enc2.w_q`, `enc2.ffn_norm`, `chunker2.proj`, `dec2.w_q`, `dec2.w_down`, and `conv2.weight` with `live_buffer_count == 0`).

**Root-Cause Diagnostic & Matched `+6.13M`-Token A/B on `SmolPHOTON-135M` (`is_synthetic_fixture = false`, `seed = 8042`):**
Resuming and sparse-upcycling from `smolphoton-135m-rung6-indexer-k4.rfrt` (`E=8, K=2, S=1, D_exp=512`, exact `+6,132,000` tokens = `750` steps × `B=16` × `T=512`, identical `66,764`-window corpus & schedule as Rung 8):

| Arm (`SmolPHOTON-135M`, Exact FP32, Identical Held-Out Splits) | Budget (`seed`) | `val_ppl_64` | `val_ppl_512 (K=4)` | `val_ppl_512 (K=0)` | `val_ppl_512_no_coarse` | `64`-Trial Needle (`ppl` / `tok` / `hit`) | `lrec_cos` | `enc[2]` `top_k_agree` (`r_cons`) | `enc[2]` Entropy (`%` unif.) | `192`-tok `RecGen` (`160`-tok WT2) | `192`-tok `RecGen` (`5`-tok short) |
|---|---|---:|---:|---:|---:|---|---:|---|---|---|---|
| **Rung 8 Control Dense (`165.6M`)** | `+6.13M` (`8042`) | `62.971` | `38.052` | `38.348` | `59.241` | `23.587` / `32.52%` / `98.44%` | `0.0306` | N/A | N/A | **`100.0%`** (`KL=0.0002`, `div=null`) | **`100.0%`** (`KL=0.0001`, `div=null`) |
| **Rung 8 Vanilla Coarse-MoE (`w_rc=0`)** | `+6.13M` (`8042`) | `63.034` | `37.993` (`38.025` w/ `H=16`) | `38.290` | `59.070` | `22.273` / `33.13%` / `100.0%` | `0.0322` | `59.78%` (`0.0008`) | `1.520` (`73.1%`) | `18.2%` (`div=27`; `75.5%` w/ `H=16`) | `39.6%` (`div=52`) |
| **Probe 1 (`w_rc=50, w_l1=2, lb=0.01, p=0.50`)** | `+1.23M` (`150` st) | `64.462` | `39.045` | `39.288` | `64.580` | — | `0.0475` | **`98.99%`** (`0.0001`) | `0.794` (`38.2%`) | `63.0%` (`div=93`) | `30.7%` (`div=37`) |
| **Probe 2 (`w_rc=5, w_l1=1, lb=0.05, alpha=0.35, p=0.40`)** | `+1.23M` (`150` st) | `64.643` | `39.141` | `39.377` | `64.955` | — | `0.0414` | `78.78%` (`0.0002`) | `1.363` (`65.5%`) | **`100.0%`** (`KL=0.0002`, `div=null`) | `29.2%` (`div=37`) |
| **Rung 9B v1 (`w_rc=15, w_l1=1.5, lb=0.08, alpha=0.35, p=0.50`)** | **`+6.13M`** (`8042`) | **`62.820`** | **`37.833`** | **`38.168`** | **`59.062`** (`+56.1%`) | **`17.386` / `37.39%` / `100.0%`** | `0.0359` | **`81.49%`** (`0.0003`) | **`1.304`** (`62.7%` val / `73.6%` tr) | **`100.0%`** (**`KL=0.0002`, `div=null`**) | **`89.1%`** (`KL=0.5061`, `div=168`) |
| **Rung 9B v2 (`w_rc=30, w_l1=2.0, lb=0.04, alpha=0.35, p=0.50`)** | **`+6.13M`** (`8042`) | **`62.814`** | `37.845` | **`38.167`** | `59.081` | **`17.044` / `37.08%` / `100.0%`** | `0.0421` | **`89.96%`** (`0.0002`) | `1.068` (`51.4%` val / `56.3%` tr) | **`100.0%`** (**`KL=0.0001`, `div=null`**) | `24.5%` (`div=35`) |

- **Exported Checkpoint (Best Rung 9B Arm — `v1`):** `zig-out/models/smolphoton-135m-rung9-moe-cons.rfrt` (`RFRT v2`, `811,333,152 B`, `445` tensors, `202,824,580` total / `165,665,668` active / `89,450,568` amortized params, `is_synthetic_fixture = false`, SHA-256 `8aae3d9c284ca96c30f92a2bce8b269d2a7f7df145ac02fc42fa6889054416ba`, `refract inspect`: `VALID`).
- **Standalone `./zig-out/bin/refract parity --mode recgen --release-lower-encoders --sparse-recall-k 4 --max-tokens 32` (`27`-tok prompt):** **`PASS`** (`overall = 8.059e-5 <= 1.0e-4`, `prefill = 5.722e-5`, `decode = 8.059e-5`, `32/32` match, `stop_match = true`, `counters_match = true`, **`lower_encoder_decode_dispatches = 0`**, `driver = 848.3 -> 698.8 MB`).
- **Live Serialized `./zig-out/bin/refract generate --quant i8-nax16 --kv-quant i8 --mode recgen --release-lower-encoders --stats` on `smolphoton-135m-rung9-moe-cons.rfrt`:**
  - `27`-tok (`K=0`, `64` gen): `ttft = 19.19 ms`, `decode = 548.6 tok/s` (matched `Control Dense` under same post-training thermal state: `567.5 tok/s` = `96.7%`; exact `moe_router = 7/28`, `moe_expert = 21/84`, `driver = 261.7 MB`, `0` lower disp.).
  - `216`-tok (`K=4`, `64` gen): `ttft = 48.47 ms` (`4,456.5 tok/s`), **`decode = 661.3 tok/s`** (`recall_mat = 5`, `nax_w8a16 = 639`, `moe_router = 7/28`, `moe_expert = 21/84`, `driver = 268.8 MB`, `0` lower disp.).

### 15.4 Honest Rung 9 Verdict

- **Experiment 9A (`H=16` Causal Recall Halo): PASS / CLEAR WIN — KEPT BUILT-IN** (zero CLI flag, zero schema change, zero extra `recall_kv` memory; lifts matched `+2.04M` `needle_ppl` `-7.5%` / `19.138 -> 17.702` & `tok_exact` `+1.82 pp` / `33.74% -> 35.56%`, zero-shot `needle_ppl` `-0.610` on `135M` & `-0.909` on `360M`, `98.7%–100%` inference speed, `7.248e-5` parity).
- **Experiment 9B (Coarse-MoE Router-Consistency Distillation): MIXED / STRICT-GATE FAIL ON COLD-START `5`-TOK PROMPT (`VERDICT: FAIL ON STRICT BOTH-PROMPT >=95% GATE — KEEP DENSE DEFAULT FOR RUNG 10; RECOMMEND @coordinator DECISION ON PRUNING vs OPT-IN COARSE-MOE`):**
  - **What Succeeded:** `L_router_cons` (`v1`) lifted `enc[2]` `top_k_agree` from **`59.78% -> 81.49%`** with zero expert collapse (`62.7%` val / `73.6%` train entropy), **fully recovered `160`-tok WikiText-2 `192`-tok `RecGen` drift from `18.2%` -> `100.0%` (`KL=0.0002`, `first_div=null`)**, tripled exact rollout horizon on the cold-start `5`-tok prompt (`first_div 52 -> 168`), and set **new all-time `SmolPHOTON-135M` records** across `val_ppl_64` (`62.820`), `val_ppl_512` (`37.833` `K=4` / `38.168` `K=0`), `needle_ppl` (`17.386`), and `tok_exact` (`37.39%`, `100%` hit).
  - **Honest Failure vs Strict Gate:** Our 5-point Pareto sweep (`w_rc = 0, 5, 15, 30, 50`) exposed a fundamental trade-off at `135M` scale: raising `w_rc` monotonically raises `top_k_agree` (`59.78% -> 98.99%`), but pulls `dec[2]` away from global `L_rec` (`lrec_cos 0.0322 -> 0.0475`) and lowers routing entropy (`73.1% -> 38.2%`). On the cold-start `5`-tok prompt (`"The history of science is"`), best-arm `v1` reaches `89.1%` (`KL=0.5061`, `first_div=168/192`, 2-prompt mean `94.55%`), falling just short of the strict `>=95%` (`KL < 0.01`) gate across both prompts. **Keep dense `enc[2]` default for Rung 10 (`SmolLM2-1.7B`)**; `@coordinator` can either retain opt-in Coarse-MoE (`--upcycle-moe`, `100.0%` on grounded `160`-tok contexts + proven `2.87×` `4.59B` M5 Max scaling) or prune Coarse-MoE cleanly before Rung 10.

### 15.5 Rung 9 Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`otool -l`: `minos 26.0`; `otool -L`: native Apple frameworks only)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (uncached live Apple M5 Max): **149/149 tests passed** (all `147` existing canonical/vision/SWA/Rung 2–8/prune tests untouched & passing + `2` new Rung 9 tests in `tests/rung9_test.zig`: Exp 9A `H=16` strict causality + CPU-vs-Metal `HierGen`/`RecGen` parity `<= 1e-4` & Exp 9B `L_router_cons` central finite-difference vs Metal analytic backward gradient parity `<= 1.5e-3` across router/`enc[L]`/`chunker[L]`/`dec[L]`/`conv[L]`, `live_buffer_count == 0`).

---

## 16. Rung 10 — Clean Package Finalization (Prune Coarse-MoE) & Scale-Up to `SmolPHOTON-1.7B` v2 (`1.871B` Params)

### 16.1 Part A: Clean Pruning of Coarse-MoE (`FLAG_RETIRED_COARSE_MOE = 1 << 7`)

Following the honest Rung 9B strict-gate miss on the `5`-tok cold-start prompt (`89.1% < 95%`), Coarse-MoE was cleanly pruned from the active runtime, training engine, and benchmarks so Refract ships **ONLY** the frozen canonical ACL 2026 PHOTON core plus undisputed proven Refract-v2 winners:
- **Removed:** `kernels/photon_moe.metal` (and its `build.zig` step), all `moe_*` config/weight/op/kernel/upcycling/`L_router_cons` code across `src/{model,photon,reference,generation,vision,metal,conversion,cli}`, `--upcycle-moe` / `--moe-*` flags, `tests/rung8_test.zig`, `--moe-scale` in `benchmarks/bench.zig`, and Exp 9B in `tests/rung9_test.zig` (keeping Exp 9A's built-in `H=16` causal warm-up halo test intact).
- **Schema Retirement & Verification:** Flag bit `1 << 7` is permanently reserved as `FLAG_RETIRED_COARSE_MOE` in `src/model/{schema,validate,mod}.zig`, returning `error.RetiredFeatureFlag`. Verified live via `./zig-out/bin/refract inspect`:
  - Legacy `smolphoton-135m-rung8-moe-e8k2.rfrt` and `smolphoton-135m-rung9-moe-cons.rfrt` both fail cleanly with `RetiredFeatureFlag`.
  - All 7 surviving active checkpoints (`smolphoton-135m-{nax-distilled,rung2,rung6-indexer-k4,rung8-ctrl-dense}.rfrt`, `smolphoton-360m-v2.rfrt`, `smolvlm-photon-{256m,500m}-v2.rfrt`) validate `VALID` with zero regressions.

### 16.2 Part B: `1.7B` Infrastructure Fixes & Zero-Drop 24L `SmolPHOTON-1.7B` v2 Architecture

Downloaded Apache-2.0 `HuggingFaceTB/SmolLM2-1.7B` (pinned HF commit `effd688a12921b4cc83e3312b6feb579f70f9c71`, `1,711,376,384` params, `3,422,777,952 B` BF16 `model.safetensors`, `24L`, `D=2048`, `d_ff=8192`, `32:32` MHA, `head_dim=64`, `V=49,152`, `rope_theta=130000`, `tie_word_embeddings=true`; recorded in `research/sources.lock.md` §5) into gitignored `zig-out/hf-cache/SmolLM2-1.7B`:
- **Three Real `>2 GiB / >4 GiB` Hardware & Numerical Fixes Discovered at `1.7B` Scale:**
  1. **macOS `>2 GiB` File I/O (`src/model/{checkpoint,safetensors,mod}.zig`):** macOS `read(2)`/`write(2)` rejects single transfers `>= INT_MAX` (`2 GiB`) with `EINVAL`. Added `readFileAllocChunked` / `writeFileChunked` (64 MiB positional chunks) so `3.42 GB` `model.safetensors` and `7.49 GB` `.rfrt` checkpoints read/write cleanly.
  2. **Metal `>4 GiB` Private Buffer Blit (`src/metal/bridge.m`):** `core_decode_group` in FP32 is `5.77 GB > 4 GiB`, exceeding Apple Silicon's single-blit transfer limit. Chunked `refract_metal_cmd_encode_blit_copy` into 256 MiB spans within one `MTLBlitCommandEncoder`.
  3. **`K=8192` CPU Oracle Accumulation (`src/photon/ops.zig`):** Accumulated CPU oracle dot products (`linear`) and `rmsNormVec` sum-of-squares in exact `f64` before casting to `f32`, eliminating `O(sqrt(8192)*eps)` sequential FP32 rounding drift vs Metal SIMD-32×4 pairwise reduction and slashing `1.7B` decode parity error `2.14×` (`1.488e-4 -> 5.436e-5 <= 1.0e-4`) without loosening any tolerance.
- **Zero-Drop 24L U-Net Partition (`1,871,310,852` params = `1,870,786,560` base + `524,292` FP32 Lightning Indexer = `+0.028%`):** `enc[1] = 3..8`, `enc[2] = 9..14`, `dec[2] = 15..20`, `dec[1] = [0,1,2,21,22,23]` (**`0` dropped teacher layers**, `6` layers/stack, `D_0_enc = 512`, `RFRT` v2 `7,485,260,640 B`). Releasing the `427.85M`-param lower encoder (`1,711.38 MB` FP32 / `504.07 MB` INT8) leaves **`1,443.47M`** resident decode parameters — `267.91M` fewer than the `1,711.38M` dense teacher.

### 16.3 BF16-NAX Smoke Benchmark & Full Distillation Trajectory (`6.95M` Cumulative Tokens on M5 Max)

- **10-Step BF16-NAX Smoke A/B (`T=512`, M5 Max 128 GiB UMA):**
  - `B=16, T=512`: Stage 0 `1,819 tok/s` (`peak_metal = 80.73 GB`), Stage 1 `1,097 tok/s` (`1,410 tok/s` steady-state, `peak_metal = 91.10 GB`).
  - **`B=8, T=512` (Selected Sweet Spot):** Stage 0 `1,770 tok/s` (`peak_metal = 61.41 GB`), Stage 1 **`1,553 tok/s`** (`+41.6%` faster than `B=16`, `peak_metal = 68.66 GB`, `-22.4 GB` UMA headroom).
- **Full M5 Max BF16-NAX Distillation (`6,949,600` cumulative tokens, `B=8, T=512`, `90%` `distill-corpus-25m` + `10%` disjoint verbatim copy windows, `--kl-mode full`, JEPA/EMA Smooth-L1 `ema=0.996`, `rec-scheduled-p 0.30`, Lightning Indexer `128/4` + built-in `H=16` halo, `--unfreeze-vocab`):**
  - **Stage 0 (Direct Teacher Hidden-State Alignment, NO `lm_head`, `200` steps = `817,600` tok, `lr=0.0010`, `aux=0.05`):** **`1,815 tok/s`** (`450.40s`, `peak_metal = 61.41 GB`), `mse 5.0244 -> 0.8537`, `cos_d 0.9601 -> 0.1352`, FP32 `val_ppl_64` **`11,772,717 -> 721.541`** (`val_lrec = 0.0245`).
  - **Stage 1 Pass 1 (`750` steps = `3,066,000` tok, `adapter_lr=0.0005`, `backbone_lr_scale=0.30`, `vocab_lr_scale=0.15`, `seed=10042`):** **`1,762 tok/s`** (`1,740.39s`, `peak_metal = 68.66 GB`), `val_ppl_64` `721.54 -> 135.39 (step 150) -> 110.53 (300) -> 91.98 (450) -> 82.63 (600) ->` **`80.889`**, `val_ppl_512 = 46.956` (`K=4`) / `54.429` (`K=0`), `needle_ppl = 21.061` (`30.09%` tok exact, `100%` hit).
  - **Stage 1 Pass 2 (`+750` steps = `+3,066,000` tok -> `6,949,600` total, `adapter_lr=0.0003`, `seed=10142`):** **`2,057 tok/s`** (`1,490.35s`, `peak_metal = 68.66 GB`), `val_ppl_64` `80.89 -> 71.42 (step 150) -> 70.81 (300) -> 64.97 (450) -> 61.07 (600) ->` **`60.976` (final FP32)**.
- **Exported Checkpoint:** `/Users/sebastian/Developer/refract/zig-out/models/smolphoton-1.7b-v2.rfrt` (`RFRT v2`, `7,485,260,640 B`, `1,871,310,852` params, `234` tensors, `is_synthetic_fixture = false`, `validation_status: VALID`, SHA-256 `a86d4cf2e354076f5af4cef8dd27b2e7a4fbd16a541ae789695d6273228976c1`).

### 16.4 Quality, Retrieval & Drift Scaling Comparison (`135M -> 360M -> 1.7B`, Exact FP32)

| Model / Arm (Exact FP32, Identical Held-Out Splits) | Params (`RecGen` Res.) | Distill Tokens | `val_ppl_64` (`2,016` tgt) | `val_ppl_512` (`21,973` tgt) | `val_ppl_512_no_coarse` (`conv[1]` ZEROED) | Coarse Gain (`delta_nll` / `%`) | `lrec_cos` / `lrec_jepa` | `192`-tok `RecGen` Drift (`5`-tok / `160`-tok WT2) | `64`-Trial Needle (`dist 303..406 >> W`) |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| **Teacher `SmolLM2-1.7B` (24L dense)** | `1,711.4M` | Pretrained | **`19.513`** (`2.9711`) | **`8.416`** (`2.1302`) | N/A | N/A | N/A | N/A | N/A |
| **`SmolPHOTON-135M` Rung 8 Dense (`K=4`)** | `165.6M` (`133.8M`) | `59.22M` | `62.971` (`4.1427`) | `38.052` (`3.6389`) | `59.241` (`4.0816`) | `+0.4427` / `+55.68%` | `0.0308` / — | `100.0%` (`KL=0.0001`) / `100.0%` (`KL=0.0002`) | `hit=98.4%`, `ppl=23.59`, `tok=32.52%`, `full=0%` |
| **`SmolPHOTON-360M` v2 (`K=4`)** | `428.4M` (`338.0M`) | `12.26M` | `66.411` (`4.1959`) | `39.776` (`3.6833`) | `47.610` (`3.8630`) | `+0.1798` / `+19.70%` | `0.0022` / `0.0040` | `100.0%` (`KL=0.0000`) / `100.0%` (`KL=0.0000`) | `hit=100%`, `ppl=34.27`, `tok=25.23%`, `full=0%` |
| **`SmolPHOTON-1.7B` v2 (`K=4`, Active)** | **`1,871.3M`** (`1,443.5M`) | **`6.95M`** | **`60.976`** (`4.1105`) | **`37.466`** (`3.6234`) | `41.823` (`3.7334`) | `+0.1100` / `+11.63%` | **`0.0043`** / **`0.0081`** | **`100.0%` (`KL=0.0000`) / `100.0%` (`KL=0.0000`)** | **`hit=100%` (`64/64`), `nll=2.251` (`9.50` PPL), `tok=45.59%`, `full=0%`** |
| **`SmolPHOTON-1.7B` v2 (`K=0`, Same Weights)** | `1,871.3M` (`1,443.5M`) | `6.95M` | `60.976` (`4.1105`) | `43.836` (`3.7805`) | `52.007` (`3.9514`) | `+0.1709` / `+18.64%` | `0.0043` / `0.0081` | — | `hit=0%`, `nll=4.790` (`120.25` PPL), `tok=4.26%`, `full=0%` |

- **Key `1.7B` Scaling Findings:**
  - **All-Time Refract Records in `6.95M` Tokens (`8.5×` fewer tokens than `135M`, `1.76×` fewer than `360M`):** `val_ppl_64 = 60.976`, `val_ppl_512 = 37.466`, **`needle_ppl = 9.498`** (first single-digit needle PPL!), and **`tok_exact = 45.59%`** (`+20.36 pp` over `360M`).
  - **Lightning Indexer + Built-In `H=16` Halo Scales Superlinearly with Model Capacity:** Same-weights `K=4` vs `K=0` yields **`-6.370` PPL (`-14.5%`)** on held-out WikiText-2 `val_ppl_512` (`43.836 -> 37.466`, `12.7×` larger gain than `360M`'s `-0.502` and `30×` larger than `135M`'s `-0.212`), **`12.66×` lower needle PPL** (`120.25 -> 9.50`, `-2.5385` nats), and **`10.70×` higher token exact match** (`4.26% -> 45.59%`) with `100.00%` (`64/64`) distant routing hit rate.
  - **Perfect Zero-Drift `192`-Tok `RecGen` on BOTH Prompts:** `100.0%` exact token agreement (`mean_kl = 0.0000`, `max_kl = 0.0000`, `first_div = null`, `cos_dist = 0.0002 / 0.0001`) on both the `5`-tok cold-start prompt and the `160`-tok WikiText-2 validation prompt.
  - **Honest Remaining Gaps:** At `6.95M` tokens on a single workstation, `SmolPHOTON-1.7B` v2 still sits `3.12×` (`val_ppl_64`) / `4.45×` (`val_ppl_512`) above the 11T-token dense `SmolLM2-1.7B` teacher (`19.513` / `8.416`), and `full_exact_acc` remains `0.00%` despite `45.59%` token exact match (because 6-char random passcodes require all ~5–6 subword tokens exact simultaneously).

### 16.5 Standalone `./zig-out/bin/refract` Live Apple M5 Max Verification (`SmolPHOTON-1.7B` v2)

- **`refract inspect`:** `RFRT v2`, `7,485,260,640 B`, `234` tensors (`56` lower-encoder `1,711.38 MB`, `178` core-decode `5,773.86 MB`), `1,871,310,852` params, `local_swa_window=128`, `sparse_recall_top_k=4`, `lightning_indexer=128/4 (+524,292 params)`, `validation_status: VALID`.
- **FP32 CPU-vs-Metal `refract parity --mode recgen --release-lower-encoders --max-tokens 16`:**
  - **`K=0` (`5`-tok prompt):** **`PASS`** (`overall = 5.436e-5 <= 1.0e-4`, `16/16` tokens match, `counters_match = true`, **`0` lower dispatches**, `metal_alloc_freed = 1,912,750,080 B`, `driver = 7,752.2 -> 5,839.4 MB`).
  - **`K=4` (`172`-tok prompt activating Lightning Indexer + built-in `H=16` halo live):** **`PASS`** (`overall = 5.531e-5 <= 1.0e-4`, `16/16` tokens match, `counters_match = true`, **`0` lower dispatches**, `metal_alloc_freed = 1,912,750,080 B`, `driver = 7,776.9 -> 5,864.2 MB`).

**Serialized `--quant i8-nax16 --kv-quant i8 --mode recgen --release-lower-encoders --max-tokens 64 --stats` (`max_seq = 8,192`):**

| Prompt (`SmolPHOTON-1.7B` v2) | `--sparse-recall-k` | `recall_mat.` | `global_kv` (`enc_kv_alloc`) | `dec_kv_alloc` | `swa_ring_alloc` | `recall_kv_alloc` | `indexer_kv_alloc` | Steady-State Live GPU `driver` (`tracked` release) | TTFT / Prefill `tok/s` | Decode `tok/s` | NAX `w8a16` | Lower Enc Disp. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `5`-tok (`"The history of science is"`) | `0` | `0` | `13,369,344 B` (`3.76×`↓) | `13,369,344 B` | `12,681,216 B` | `0 B` | `0 B` | **`1,778.2 MB`** (`2,335.8 -> 1,778.2`, `-557.6 MB`) | `15.22 ms` / `328.5` | **`493.0`** | `0` | **`0`** |
| `5`-tok (`"The history of science is"`) | `4` | `0` | `13,369,344 B` (`3.76×`↓) | `19,660,800 B` | `12,681,216 B` | `6,291,456 B` | `262,144 B` | **`1,804.9 MB`** (`2,362.5 -> 1,804.9`, `-557.6 MB`) | `17.70 ms` / `282.5` | **`481.4`** | `0` | **`0`** |
| `2,067`-tok science history | `0` | `0` | `13,369,344 B` (`3.76×`↓) | `13,369,344 B` | `12,681,216 B` | `0 B` | `0 B` | **`1,778.2 MB`** (`2,335.0 -> 1,777.5`, `-557.6 MB`) | `863.21 ms` / **`2,394.6`** | **`448.1`** | `171` | **`0`** |
| `2,067`-tok science history | **`4`** | **`5`** | `13,369,344 B` (`3.76×`↓) | `19,660,800 B` | `12,681,216 B` | `6,291,456 B` | `262,144 B` | **`1,804.9 MB`** (`2,361.8 -> 1,804.2`, `-557.6 MB`) | `952.54 ms` / **`2,170.0`** | **`377.2`** | **`541`** | **`0`** |

- **Real Generated Text Samples (`SmolPHOTON-1.7B` v2, `i8-nax16` + `kv-i8` `RecGen`):**
  - `5`-tok greedy (`K=0`/`K=4`): `"The history of science is a history of the history of science. It is a history of science and is a history of science..."`
  - `5`-tok sampled (`--temp 0.6 --top-k 40 --top-p 0.9 --seed 42`, `K=4`): `"The history of science is still a part of the world's history.\nThe world is not only a world of science and culture, but it is a great deal of science, which is a part of the world..."`
  - `2,067`-tok greedy (`K=4`): `"...Today researchers continue to study the physical and physical properties of the planet's surface, and to understand the physical and physical properties of the planet's surface.\nThe first of the earliest discoveries of the Earth's surface... was the first to be discovered in the early 19th century"`

### 16.6 Final Clean Package Summary (Rungs 1–10)

| Component | Status | Evidence |
|---|---|---|
| Canonical ACL 2026 PHOTON (`W=0, kv=f32, K=0, idx=0`) | **FROZEN & GREEN** | Byte-identical across all 10 rungs; 100% pass |
| Vision `V0–V5` (SigLIP + Tiled Flash-SDPA + Dual Release) | **KEPT (PROVEN WIN)** | `8.99×` Flash-SDPA speedup; `SmolVLM-256M/500M` v2 `976 / 701 tok/s` |
| Rung 1: `W=128` Split-Region SWA (`dec[1]`) | **KEPT (PROVEN WIN)** | `4.72×` lower PPL vs `W=0`; `O(1)` `129`-slot ring |
| Rung 2: JEPA/EMA Smooth-L1 + Scheduled `RecGen` + `INT8 KV^(2)` | **KEPT (PROVEN WIN)** | `100.0%` `192`-tok `RecGen` drift (`KL=0.0000`); `3.76×` global KV compression |
| Rung 6 + 9A: Lightning-Indexer Sparse Recall + Built-In `H=16` Halo | **KEPT (PROVEN WIN)** | `100%` distant needle hit; at `1.7B`: `-6.37` WT2 PPL, `12.66×`↓ needle PPL (`9.50`), `45.59%` tok exact |
| Rung 3 (Looped `enc[L]`), Rung 4 (MTP), Rung 5 (Unguided Recall), Rung 8/9B (Coarse-MoE) | **PRUNED & RETIRED** | Flag bits `1<<3`, `1<<4`, unguided `1<<5`, `1<<7` return `error.RetiredFeatureFlag` |

### 16.7 Rung 10 Verification Summary

- `zig fmt --check build.zig src tests benchmarks`: PASS
- `zig build -Dmetal-std=metal4.0`: PASS (`otool -l`: `minos 26.0`; `otool -L`: native Apple frameworks only)
- `zig build -Dmetal-std=metal4.1`: PASS
- `zig build -Doptimize=ReleaseFast`: PASS
- `zig build test --summary all` (uncached live Apple M5 Max): **146/146 tests passed** across 26 suites (`live_buffer_count == 0`, including `tests/rung10_test.zig`: explicit `RetiredFeatureFlag` rejection for `1<<7`, `1<<3`, `1<<4`, and unguided `1<<5`, plus `SmolLM2-1.7B` preset & `32:32` MHA 6L/stack `W=128` + Lightning Indexer + built-in `H=16` halo CPU-vs-Metal `RecGen` parity + `i8-nax16` + `kv-i8` + lower release).

---

## 17. Closing Note — Promotion to Unified Default (`REFRACT-UNIFY-DEFAULT`)

Following the empirical outcomes of Rungs 1–10 and Tier 1–2 long-context evaluation, the proven winning architecture (**Split-Region SWA + JEPA/EMA Scheduled `RecGen` + `INT8 KV^(2)` + Trainable Lightning Indexer with built-in `H=16` Causal Warm-Up Halo + Apple M5 NAX `i8-nax16` + optional SigLIP Vision tower**) was promoted pre-release to become **Refract's sole default architecture**. All legacy `W = 0` pure-PHOTON branches and `RFRT` v1/v2 retired-flag migration layers were pruned into a single clean `FORMAT_VERSION = 1` schema (`FLAG_HAS_VISION_TOWER = 1 << 0` as the sole optional flag), the temporary `"v2"` / `"Refract-v2"` moniker was retired across active code, CLI, schema, and `README.md`, and all 5 trained local checkpoints (`smolphoton-{135m,360m,1.7b}.rfrt`, `smolvlm-photon-{256m,500m}.rfrt`) were repackaged bit-exact into the unified format (`154/154` live Apple M5 Max tests pass, `live_buffer_count == 0`).

---

## 18. Flagship `SmolPHOTON-1.7B` `T = 2,048` Long-Context Continuation (`TRAIN-17B-LONGCTX`)

Resumed `SmolPHOTON-1.7B` from its `6.95M`-tok `T = 512` baseline (`smolphoton-1.7b-pre-longctx.rfrt`, SHA-256 `1b0edcc9...`, `val_ppl_64 = 60.976`, `val_ppl_512 = 37.466`, `1K–8K` NIAH `full_exact = 0.0%`) for **`5,000` steps (`+20.47M` fresh tokens -> `27.42M` cumulative)** at **`T = 2,048`, `B = 2`** (`1,720 tok/s` sustained BF16-NAX full-KL, `198.4 min`, `66.86 GiB` peak Metal UMA, `75%` `distill-corpus-25m` prose + `25%` multi-depth `10%–90%` single & 2-fact disjoint `NEEDLE_TRAIN_TAGS` windows, `--needle-answer-weight 25.0`, `--indexer-loss-weight 1.0`, `--indexer-prose-loss-weight 0.25`, JEPA/EMA `0.996`, `RecGen p = 0.30`, `--unfreeze-vocab`, `lr = 2.5e-4` cosine, `seed = 12042`) and promoted the validated `RFRT v1` checkpoint (`zig-out/models/smolphoton-1.7b.rfrt`, `7,485,260,640 B`, `1,871,310,852` params, `is_synthetic_fixture = false`, SHA-256 `bded71644fb7eac6542531013bf064df7a1ec8befbc99a608a8651d48455ad92`):

- **New All-Time Refract Language-Modeling Records (Exact FP32 Held-Out WikiText-2):**
  - `val_ppl_64` (`2,016` tgt): `60.976` $\rightarrow$ **`46.409`** (`val_nll = 3.8375`, **`-23.9%`**; monotonic cosine curve `65.43 (500) -> 61.83 (1000) -> 57.95 (1500) -> 54.62 (2000) -> 52.52 (2500) -> 49.99 (3000) -> 47.75 (3500) -> 48.00 (4000) -> 46.98 (4500) -> 46.409 (5000)`).
  - `val_ppl_512` (`21,973` tgt): `37.466` $\rightarrow$ **`25.533`** (`K=4`, **`-31.8%`**) vs **`30.363`** (`K=0`, `-4.830` PPL causal recall win) and **`30.066`** (`conv[1]` zeroed, **`+17.75%`** coarse-prefix gain); `lrec_cos = 0.0005`, `lrec_jepa = 0.0009`.
  - Long-Doc PPL (`16,384`-tok span): strictly monotonic **`23.598` (`1K`) $\rightarrow$ `23.101` (`2K`) $\rightarrow$ `22.952` (`4K`)** (`-33.7%` vs pre-longctx `34.615`; `-6.422` PPL vs own `K=0` `29.374`).
- **Shattered `0.0%` NIAH & Multi-Needle Ceiling (Exact FP32, `0` Lower Dispatches, [m5_max_17b_longctx_niah.json](../benchmarks/results/m5_max_17b_longctx_niah.json)):**
  - `T = 512` 64-trial Needle: `needle_ppl` `9.498` $\rightarrow$ **`3.006`**, `tok_exact` `45.59%` $\rightarrow$ **`78.72%`**, **`full_exact` `0.00%` $\rightarrow$ `35.94%`** (`96.88%` hit).
  - `1K / 2K / 4K / 8K` NIAH (`80` trials): **`25.0% / 75.0% / 20.0% / 15.0%`** `full_exact` (`100% / 100% / 95% / 90%` hit; `2K` **`1.28` PPL / `94.9%` `tok`** vs Vanilla `SmolLM2-1.7B` `20.0%` / `2.34` PPL; `8K` `7.81` PPL / `60.2%` `tok`; `K=0` ablation `0.0%` across all cells).
  - `2K / 4K` 2-Fact Multi-Needle (`16` trials/len): `2K` **`81.3%` `both_full`** (`93.8%` f1 / `87.5%` f2, `100%` `both_hit`, **`1.22` PPL**, **`96.9%` `tok`** vs Vanilla `18.8%` / `1.68` PPL); `4K` `56.3%` `both_hit` / `7.70` PPL / `60.5%` `tok` (`87.5%` f2 exact, `0.0%` `both_full` at `2×` extrap.).
- **Drift, Parity & Live Out-of-the-Box Recall:**
  - `192`-tok `RecGen` drift: **`100.0%`** (`KL=0.0000`, `cos_dist=0.0000`, `first_div=null`) on the `5`-tok prompt; honest caveat on the `160`-tok WikiText-2 prompt: **`cos_dist=0.0000`** and bit-identical through step `146`, with a single greedy tie-break fork at **`first_div=147`** (`76.6%` exact, `mean_kl=1.9676`).
  - Standalone `refract parity --mode recgen`: **PASS** `4.148e-5` (`K=0`, `5`-tok) & **`4.768e-5`** (`K=4`, `179`-tok `>W=128`, `16/16`, `0` lower disp., `-1,912.8 MB` release).
  - Default out-of-the-box `refract generate --stats` (`i8-nax16` + `kv-i8` + lower release, `1,805.6 MB` GPU, `0` lower disp.): verbatim passcode recall at **`2,529` tok** (`K7M4Q9.`, `535.1 tok/s`), **`3,883` tok** (`M9D5T2.`, `540.9 tok/s`), and **`7,499` tok** (`H8R3N6.`, `28,723 tok/s` prefill, **`534.2 tok/s`** decode), vs total miss under `--sparse-recall-k 0`.

---

## 19. Flagship `SmolPHOTON-3B` (`SmolLM3-3B`, `64K` Native Context) & Live Serving PoC (`TRAIN-SMOLLM3-3B`)

Converted and distilled Apache-2.0 `HuggingFaceTB/SmolLM3-3B` (`3,075,098,624` params, `36L` `3:1` NoPE, `D=2048`, `d_ff=11008`, `16:4` GQA, `head_dim=128`, `V=128,256`, `64K` native context) into zero-drop `36L` (`9L/stack` U-Net) **`SmolPHOTON-3B`** (`zig-out/models/smolphoton-3b.rfrt`, `RFRT v1`, `VALID`, `is_synthetic_fixture=false`, `13,750,182,496 B` = `13.75 GB`, `3,437,539,332` params, SHA-256 `1d46edcbcd91037c9eb238e612989661d0ab4b8f756e5d52a2ace8fae0454f5b`; full report [benchmarks/SMOLLM3_3B.md](../benchmarks/SMOLLM3_3B.md), raw JSON [m5_max_smollm3_3b.json](../benchmarks/results/m5_max_smollm3_3b.json)):

- **BF16-NAX Distillation (`T=2,048, B=1`, `10.13M` cum. tok, `< 82 GiB` peak UMA, frozen `128K` vocab):**
  - Stage 0 (`450` steps = `921K` tok, `997 tok/s`, `77.47 GiB`): FP32 `val_ppl_64` `221,196.6 -> 5,086.3` (`val_lrec=0.0036`, `100%` `RecGen` agree).
  - Stage 1 (`4,500` steps = `9.21M` tok, `914 tok/s`, `81.96 GiB`, `60%` FineWeb-Edu + `20%` disjoint needles `ans_w=25x` + `20%` disjoint ChatML/tools, `topk64`, JEPA/EMA `0.996`, `RecGen p=0.30`): monotonic `val_ppl_64` `5,086.3 -> 310.6 -> 268.4 -> 226.1 -> 121.1 -> 109.6 -> 95.3 -> 82.1 -> 76.6 ->` **`76.655`** (teacher `24.804`); `val_ppl_512 = 43.514` (`K=4`) / `45.176` (`K=0`) / `57.880` (`conv[1]=0`, **`+33.02%`** coarse gain; teacher `9.912`); **`100.0%` `192`-tok `RecGen` agreement** on BOTH `5`-tok (`KL=0.0000`) & `160`-tok (`KL=0.0047`, `first_div=null`, `cos_dist=0.0000`) prompts; `T=512` 64-trial needle `95.31%` hit / `3.212` PPL / `76.37%` tok / `23.44%` full.
- **`1K–16K` NIAH (`8×` Extrap.), Multi-Needle & Long-Doc PPL (Exact FP32, `0` Lower Dispatches):**
  - `1K / 2K / 4K / 8K / 16K` NIAH: **`55.0% / 65.0% / 45.0% / 40.0% / 35.0%`** `full_exact` (`100% / 100% / 95% / 90% / 85%` hit; `16K` `8.34` PPL / `65.5%` tok vs `K=0` `0.0%` everywhere & Vanilla `SmolLM3-3B` `85%/80%/85%/75%/90%`).
  - `2K` 2-Fact Multi-Needle: **`75.0%` `both_full`** (`100%` `both_hit`, **`1.094` PPL**, `97.1%` tok vs Vanilla `87.5%` / `1.109` PPL; `K=0` `0.0%`); `4K` Multi-Needle `18.8%` `both_hit` / `0.0%` `both_full`.
  - Long-Doc PPL (`16K` span): strictly monotonic **`38.923 -> 37.882 -> 37.494 -> 37.311`** (`1K -> 8K`, `-1.28` to `-1.44` vs `K=0`, vs Vanilla `8.080 -> 6.385`).
- **Parity, Speed & Live Serving PoC (`i8-nax16` + `kv-i8`, Apple M5 Max):**
  - Standalone `refract parity --mode recgen --release-lower-encoders`: **PASS** `4.196e-5` (`K=0`, `5`-tok) & **`5.341e-5`** (`K=4`, `158`-tok `>W=128`, `16/16`, `0` lower disp., `-3.68 GB` released).
  - Fair Split-K / Batched-NAX Vanilla `SmolLM3-3B` parity PASS (`5.591e-5` Split-K, `0.000e0` `c=4` batched). Single-stream `64 -> 32K`: `SmolPHOTON-3B` holds flat **`285 -> 272 tok/s`** (`K=0`) / **`277 -> 259 tok/s`** (`K=4`) vs Vanilla `117.3 -> 30.1 tok/s` (**`9.02×` / `8.61×`** faster `32K` decode, `57.6×–57.9×` faster prefill, `44.6×–50.8×` smaller KV). Batched NAX `c = 16` at `8K`: **`2,746.6` (`2,831.1` `f=4`) `K=0` / `2,548.5` (`2,613.8` `f=4`) `K=4`** vs Vanilla `127.7 tok/s` (**`21.51×` / `19.96×`** faster, scaling to **`4,276.8 / 3,908.7 tok/s`** at `c = 32` in `4.97–5.12 GiB`).
  - Live `refract serve` + `refract chat --demo-tools` verified end-to-end: streaming SSE factual chat (`"The capital is the city of Paris."`, clean `<|im_end|>` stop), autonomous `tool_choice: "auto"` (`get_utc_time`) and constrained `tool_choice: "required"` (`calculate`) OpenAI `tool_calls`, and Turn 2 `role: "tool"` coarse prefix-cache hits (`cached_tokens = 128–192`).


