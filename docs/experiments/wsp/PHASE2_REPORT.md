# REFRACT — Analytical PHOTON Conversion, Phase II Report (`exp/wsp`)

- **Repository:** `https://github.com/CerebralCoding/refract`
- **Branch:** `exp/wsp` (pre-experiment `main`: `45411d9185639475f4484611fa91a935e4c2c718`; Phase II starting SHA: `a5ea1278d9f2e6d2e816f948bb8ec6ee32595307`)
- **Date:** 2026-12-14 / 2026-12-15
- **Hardware:** Apple M5 Max (`Apple10`, Metal 4, `supports_bfloat16=true`, `107.52 GiB` GPU working set, `128 GiB` UMA, macOS 26.0+)
- **Toolchain:** Native Zig `0.17.1` + Metal 4 (`-Doptimize=ReleaseFast`), zero Python/PyTorch/MLX runtime or compiler dependencies
- **Research Constraint:** Strictly gradient-free operator compilation (forward-only activations, algebraic composition, SVD/QR/Cholesky, prior-centered dual-ridge regression with per-channel validation selection, deterministic validation acceptance). Zero backpropagation, AdamW, LoRA training, or student-logit distillation.
- **Machine-Readable Ledger:** `docs/experiments/wsp/phase2_ledger.jsonl` (302 records; Phase I `REPORT.md`, `SPEC.md`, and `ledger.jsonl` preserved unmodified)

---

## 1. Executive Summary

Phase II moved beyond Phase I's `full-dec1` hierarchical augmentation (`64/64` fine layers, $L_{\mathrm{eff}} = 65.75 > 64$) to **real, serialized, reduced-depth Qwen3.8-27B and Qwen3.5-0.8B PHOTON models** executing **strictly fewer effective layers per token than native Qwen**, paired with **runtime-integrated Metal 4-region One-Softmax Coarse Background attention** and **rigorous, leak-free evaluation**.

### Headline Results on Untouched `val_test` (`val_0500..0900`, `sha=75c96a211abf`, Forced-Token `RecGen`, `H=1024`)

| Qwen3.8-27B Model | `dec[1]` Layers | $L_{\mathrm{eff}}$ vs 64 | Total Params | `K=16, bg=none` PPL ($\Delta$ vs Native) | `K=4, bg=mean` PPL | `K=0, bg=mean` PPL | Decode (`K=16`) | Decode (`K=0, mean`) | Lower-Enc Dec Disp | Capabilities (`17` tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native HINT8** (`qwen38-27b-official-hint8.rfrt`) | 64 | `64.00` | 27.7B | **`4.535`** (`0.00%`) | — | — | `18.53 tok/s` | — | N/A | — |
| **Phase I `full-dec1` Control** (`exp-wsp-...-fulldec1-...rfrt`) | 64/64 | `65.75` (`+2.7%`) | 35.04B | `4.694` (`+3.50%`) | `5.188` | `5.271` | `12.91 tok/s` | `14.21 tok/s` | `0` | `9/17` |
| **Phase II `dec60` Compiled Macro-Block** (`L12–L15`) | **60/64** (`-6.25%`) | **`61.75`** (`-3.5%`) | **33.51B** (`-1.52B`) | **`4.690`** (**`+3.42%`**) | **`5.124`** | **`5.249`** | **`13.76 tok/s`** (`+6.6%`) | **`15.18 tok/s`** (`+6.8%`) | **`0`** | **`9/17`** |
| **Phase II `dec56` 8-Layer Compiled** (`L5,9..17,30,32`) | **56/64** (`-12.5%`) | **`57.75`** (`-9.8%`) | **31.99B** (`-3.04B`) | **`4.700`** (**`+3.64%`**) | **`5.184`** | **`5.280`** | **`14.69 tok/s`** (`+13.8%`) | **`16.21 tok/s`** (`+14.1%`) | **`0`** | **`10/17`** |

1. **Genuine Reduced-Depth 27B PHOTON Beats Phase I `full-dec1` on the Untouched Test Set:**
   - Compiling an entire contiguous 4-layer Qwen macro-block (`L12–L15` = 3 GDN + 1 Full-Attention) into `L11`/`L16` via per-channel prior-centered dual-ridge SwiGLU compilation (`dec1=60/64`, $L_{\mathrm{eff}}=61.75 < 64$) achieves **`4.690` PPL (`+3.42%` vs matched Native HINT8)** — strictly outperforming Phase I `full-dec1` (`4.694`) while saving **1.52B parameters**, **1.45 GB GPU weights**, **6.25% SWA/recall/GDN cache**, matching capabilities (`9/17`), and running **`+6.6%` faster** (`13.76` vs `12.91 tok/s`) with **`0`** lower-encoder decode dispatches.
   - Compiling **8 layers (`-12.5%` fine backbone: 6 GDN + 2 Full-Attention, `dec1=56/64`, $L_{\mathrm{eff}}=57.75 < 64$)** achieves **`4.700` PPL (`+3.64%` vs matched Native HINT8)** on untouched `val_test` — comfortably inside the `<= 5%` target while cutting **3.04B parameters**, **2.91 GB GPU weights**, **12.5% SWA/recall/GDN cache**, achieving **`10/17`** capabilities, and delivering **`+13.8%` to `+14.1%` measured decode speedup** (`14.69` / `16.21 tok/s`) over Phase I `full-dec1`.
2. **Why Phase I's `dec1=44/64` Collapsed (`90.52`, `+1617%`) — Solved:**
   - Full 64-layer profiling of Qwen3.8-27B revealed a sharp bimodal sensitivity structure: `L0` (`BI=0.9108`, `raw_comm=0.9923`) and `L50–L63` (`raw_comm=0.10–0.42`) are load-bearing, while `L1–L17` and `L29–L33` have `BI=0.0057–0.024` and `compiled_comm=0.0106–0.039` (up to **8.38× lower** after SwiGLU `w_down` compilation on `L3`).
   - Replacing uniform/early deletion with sensitivity-guided selection + per-channel dual-ridge SwiGLU `w_down` compilation cuts standalone PPL degradation over matched `raw_deletion` by **8.4×** at `dec1=56/64` (`+10.63% -> +1.26%`), **2.6×** at `dec1=52/64` (`+31.96% -> +12.28%`), and **11.5×** at `dec1=44/64` (`+552.75% -> +47.86%`, a **33.8×** improvement over Phase I's `90.52` at identical `44/64` depth).
3. **Runtime-Integrated Metal 4-Region One-Softmax Coarse Background (`P2-G6`):**
   - Implemented `summarize_kv_blocks_f32` and `causal_sdpa_swa_recall_bg_f32` directly in `kernels/photon_ops.metal` and `MetalSession` (opt-in `--one-softmax-bg mean`), verified to `rel_l2 <= 1e-6` (all-refined vs 3-region) and `<= 1e-5` (mixed selective recall + unrefined coarse mean vs FP64 CPU reference) with zero double-counting and zero buffer leaks (`AWSP-P2-G6`).
   - On real Qwen3.8-27B (`H=1024`, `val_dev`), `bg=mean` strictly improves RecGen PPL at every `K ∈ {0, 1, 4, 16}` with `<= 0.5%` latency cost (`65.0 MB` cache). At long context (`0.8B`, `H=4096`, `val_test`, `cov=0.125`), `bg=mean` cuts `K=0` PPL by **1.86 points (`19.454 -> 17.590`)**, beating `K=4` sparse-only (`18.557`) with zero recall materialization.
4. **Honest Negative & Mixed Findings (Explicitly Documented):**
   - **Zero-gradient Lightning Indexer routing fails tight multi-needle retrieval (`0/4` at `K=4`, `elig=28..34` with distractors)** on both 0.8B and 27B; Phase I's `K=16` 236-token needle had `elig < K` and did not stress sparse routing.
   - **Long-horizon RecGen vs Native gap under tight recall:** At `H=4096` on `0.8B` (`cov=0.300` at `K=16`), RecGen PPL is `15.747` vs Native `11.836` (`+33.0%`), showing that sparse routing accuracy — not `dec[1]` depth or RecGen bottleneck drift — is now the primary long-context bottleneck.
   - **Non-speculative decode speed vs Native HINT8 on 27B:** Even at `dec1=56/64` (`14.69–16.29 tok/s`), PHOTON's `MetalSession` still trails native `Qwen38MetalSession` (`18.53 tok/s`) at `H=1024` because native Qwen3.8 uses fused W8A8/INT8-NAX kernels not yet ported to PHOTON's `dec[1]` path. At `H=4096` on `0.8B`, however, O(1)-SWA RecGen (`210.5` full-dec1 / `221.0 tok/s` dec23) **already surpasses** Native HINT8 (`200.3 tok/s`, `+5.1%` / `+10.4%` faster).
   - **Coarse GDN linear transition predictors (`P2-G4`):** Richer `pos_concat_proj` (`d_z=128`) features beat matched per-head naive mean-pooling by up to `2.87×` on `L0` and fast-decay heads, but deeper `L32`/`L62` long-memory heads on 27B still perform better under native nonlinear coarse GDN layers than linear WY factor regression.

---

## 2. Gate Status Summary (`P2-G0` – `P2-G8`)

| Gate | Milestone | Status | Summary of Verified Evidence |
|---|---|---|---|
| **P2-G0** | Reproducible Phase I controls & parity | **`MODEL_PASS`** | All HF source shards & Phase I controls verified by SHA-256; exact target-count parity (`native_targets == cand_targets`) asserted in code; BF16 vs Native HINT8 separated (`+0.15%` 0.8B, `+0.10%` 27B). |
| **P2-G1** | Disjoint eval, CI, KL, hierarchy & routing stress | **`MODEL_PASS` (routing `FAIL` honestly surfaced)** | 3-way disjoint partitions (`cal=389,604`, `val_dev=31,023`, `val_test=27,385` tok); 1,000-sample paired bootstrap CI + streamed FP64 KL; 4.4× hierarchy gain at `K=0` on both 0.8B & 27B; multi-needle (`K=4, elig=28..34`) exposed `0/4` zero-gradient indexer limit. |
| **P2-G2** | Actual forced-token `MetalSession` RecGen & drift | **`MODEL_PASS`** | True `stepForcedToken` HierGen vs RecGen up to `H=2048` (0.8B) and `H=1024` (27B); `lower_enc_decode_dispatches == 0` everywhere; 27B RecGen vs HierGen drift `< 0.6%` PPL (`-0.19%` dec60, `-0.57%` dec56, `+0.44%` full-dec1); closed-loop RecGen re-evaluation implemented. |
| **P2-G3** | Real pretrained nonlinear macro-block compilation | **`REAL_OPERATOR_PASS` / `MODEL_PASS`** | Full 24L (0.8B) and 64L (27B) compilability profiles; per-channel validation $\lambda_c^*$ dual-ridge SwiGLU compilation beats matched `raw_deletion` by `8.4×` (27B `56/64`), `2.6×` (`52/64`), and `11.5×` (`44/64`). |
| **P2-G4** | GDN lifting & richer causal transition predictors | **`MIXED` (`REAL_OPERATOR_PASS` on `L0`/fast, negative on deep 27B long-memory)** | Fixed window-boundary SSM reset and matched per-head naive baselines across `L0/L12/L22` (0.8B) and `L0/L32/L62` (27B); exact WY parity `1.37e-8..2.8e-7`; `pos_concat_proj dz=128` beats matched naive up to `2.87×` on early/fast heads, but deep `L32/L62` long heads favor native nonlinear coarse GDN. |
| **P2-G5** | Reduced fine-resolution backbone serialized | **`MODEL_PASS`** | Three real reduced-depth checkpoints exported & validated (`VALID`): `0.8B dec23/24`, `27B dec60/64` ($L_{\mathrm{eff}}=61.75$), and `27B dec56/64` ($L_{\mathrm{eff}}=57.75$), forming a real quality/depth/speed Pareto frontier. |
| **P2-G6** | Opt-in Metal 4-region One-Softmax Coarse Background | **`RUNTIME_INTEGRATED` / `MODEL_PASS`** | Native Metal kernels (`summarize_kv_blocks_f32`, `causal_sdpa_swa_recall_bg_f32`) with `AWSP-P2-G6` parity (`<= 1e-6` all-refined, `<= 1e-5` mixed vs CPU); improves real 0.8B & 27B RecGen PPL at tight `K` (`-1.86` PPL at `0.8B H=4096 K=0`, strictly positive across all `K` on 27B `val_dev`) with full UMA accounting. |
| **P2-G7** | RFRT round-trip, BF16 vs HINT8, latency/UMA profiling | **`MODEL_PASS` (native W8A8 port deferred to Phase III)** | All exported checkpoints `refract inspect` `VALID`; BF16 vs HINT8 isolated; measured `+6.6%` (`dec60`) and `+13.8%` (`dec56`) real decode speedup over `full-dec1`, and `+10.4%` speedup over Native HINT8 on 0.8B at `H=4096`. |
| **P2-G8** | Frozen one-shot confirmation on untouched `val_test` | **`MODEL_PASS`** | Frozen 0.8B & 27B models evaluated once on untouched `val_test` (`sha=75c96a211abf`): 27B `dec60` (`+3.42%`) and `dec56` (`+3.64%`) both pass `<= 5%` vs matched Native HINT8 with `0` capability drop (`9/17` / `10/17`). |

---

## 3. Immutable Artifacts & Phase II Exported Checkpoints

All source HF weights and Phase I RFRT controls remain untouched (hashes in `PHASE2_SPEC.md`). New Phase II checkpoints (stored outside git in `zig-out/models/`):

| Checkpoint | Path | Params | File Size | `dec[1]` / $L_{\mathrm{eff}}$ | RFRT Manifest SHA-256 (`refract inspect`) | Validation |
|---|---|---:|---:|---|---|---|
| **0.8B `dec23` Compiled** | `zig-out/models/exp-wsp-p2-qwen35-0.8b-dec23-compiled-hint8pc.rfrt` | `1,296,799,332` (`-31.2M`) | `2.10 GiB` | `23/24` (`L12` -> `L11`) / `24.25` | `7f0b7337f8d23fa9502202007664f378b23b4c9a68dc5e0b5a469c0a6b3f4fea` | `VALID` (`max_ctx=4096`) |
| **27B `dec60` Macro-Block** | `zig-out/models/exp-wsp-p2-qwen38-27b-dec60-macroblock-hint8pc.rfrt` | `33,513,239,684` (`-1.52B`) | `35.68 GiB` | `60/64` (`L12–15` -> `L11,L16`) / **`61.75`** | `942ddf909bb306f974aaa6b9ed89dee7091cae40b1255e2ffb1af2cf846408af` | `VALID` (`max_ctx=4096`) |
| **27B `dec56` 8L Compiled** | `zig-out/models/exp-wsp-p2-qwen38-27b-dec56-compiled-hint8pc.rfrt` | `31,991,164,900` (`-3.04B`) | `34.27 GiB` | `56/64` (`L5,9,11,13,15,17,30,32`) / **`57.75`** | `c3054dc0b13440524d84a290472dbdae0c9fdacdff0a9ef1246dee2dd265b9ce` | `VALID` (`max_ctx=4096`) |

---

## 4. P0 — Evaluation Methodology, Hierarchy Ablation & Actual RecGen Drift (`P2-G0`, `P2-G1`, `P2-G2`)

### 4.1 Disjoint 3-Way Partitions & Target Parity (`P2-G0`/`P2-G1`)
- **Calibration (`cal`):** `wikitext2-full/train_0000..5900` (`60` files, `389,604` tokens, `sha=6ac2ee1b084d`).
- **Validation (`val_dev`):** `wikitext2-full/val_0000..0400` (`5` files, `31,023` tokens, `sha=6d2b4322f996`).
- **Untouched Test (`val_test`):** `wikitext2-full/val_0500..0900` (`5` files, `27,385` tokens, `sha=75c96a211abf`) — never accessed until final frozen `P2-G8` confirmation.
- **BF16 vs HINT8 Separation (`val_dev`):**
  - **Qwen3.5-0.8B (`24×512 = 12,264` targets):** Native BF16 `ppl = 16.939` (`nll=2.8296`) vs Native HINT8 `ppl = 16.965` (`+0.15%`, 95% CI `[+0.05%, +0.26%]`).
  - **Qwen3.8-27B (`16×512 = 8,176` targets):** Native BF16 `ppl = 6.224` (`nll=1.8285`) vs Native HINT8 `ppl = 6.231` (`+0.10%`, 95% CI `[-0.01%, +0.21%]`).

### 4.2 Hierarchy vs Recall Ablation Matrix (`val_dev`, `T=512`, `W=128`, `B=16`, `bos_sink=false`)

| Model | `K` | Max End Coverage | Prefixes ON PPL ($\Delta$, 95% CI) | Prefixes OFF PPL ($\Delta$) | Streamed KL (ON) | Top-1 (ON) | Hierarchy Effect |
|---|---:|---:|---|---:|---:|---:|---|
| **0.8B** (`12,264` tgt) | `0` | `0.25` | `18.267` (`+7.84%`, `[+5.73, +10.01]`) | `22.806` (`+34.64%`) | `0.0866` | `89.9%` | **4.4× less PPL penalty** |
| **0.8B** | `1` | `0.28` | `18.021` (`+6.39%`) | `20.864` (`+23.17%`) | — | — | 3.6× less PPL penalty |
| **0.8B** | `4` | `0.38` | `17.600` (`+3.90%`) | `19.000` (`+12.17%`) | `0.0510` | `92.0%` | 3.1× less PPL penalty |
| **0.8B** | `16` | `0.75` | `17.097` (`+0.93%`, `[+0.37, +1.47]`) | `17.742` (`+4.74%`) | `0.0212` | `93.8%` | 5.1× less PPL penalty |
| **27B** (`8,176` tgt) | `0` | `0.25` | `6.631` (`+6.52%`, `[+5.25, +7.90]`) | `8.013` (`+28.73%`) | `0.0570` | `92.4%` | **4.4× less PPL penalty** |
| **27B** | `1` | `0.28` | `6.600` (`+6.03%`) | `6.684` (`+7.39%`) | — | — | `-1.36 pp` gain |
| **27B** | `4` | `0.38` | `6.462` (`+3.81%`) | `6.431` (`+3.32%`) | `0.0317` | `94.9%` | `+0.49 pp` (recall dominates) |
| **27B** | `16` | `0.75` | `6.320` (`+1.54%`, `[+1.08, +2.04]`) | `6.275` (`+0.81%`) | `0.0189` | `95.8%` | `+0.73 pp` (recall dominates) |

*Key insight:* On both 0.8B and 27B, the analytical PHOTON hierarchy cuts SWA-only (`K=0`) PPL degradation by **4.4×**. Once `K >= 4` supplies exact BOS/historical blocks on 27B, uncalibrated Dual-Ridge coarse prefixes add ~`+0.5–0.7 pp` mild interference compared to zero-prefix recall.

### 4.3 Actual Forced-Token `MetalSession` HierGen vs RecGen Drift (`P2-G2`, `val_dev`, `lower_disp = 0`)

| Model | `H` (Updates) | `K` / `bg` | HierGen PPL | RecGen PPL ($\Delta$) | Mean KL | Top-1 / Top-5 | True Cov | Free Greedy Match | RecGen tok/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **0.8B `full-dec1`** | `64` (`4`) | `16` / `none` | `13.369` | `13.343` (`-0.19%`) | `0.00136` | `1.000 / 1.000` | `1.000` | `64/64` | — |
| **0.8B `full-dec1`** | `1024` (`64`) | `16` / `none` | `9.887` | `10.127` (`+2.42%`) | `0.05815` | `0.950 / 0.996` | `0.696` | `128/128` | `171.4` |
| **0.8B `full-dec1`** | `2048` (`128`) | `16` / `none` | `11.607` | `11.861` (`+2.19%`) | `0.07523` | `0.929 / 0.992` | `0.473` | `128/128` | `169.3` |
| **0.8B `dec23`** | `2048` (`128`) | `4` / `none` | `13.533` | `13.370` (`-1.21%`) | `0.10414` | `0.911 / 0.990` | `0.287` | `128/128` | `211.8` |
| **27B `full-dec1`** | `64` (`4`) | `16` / `none` | `5.679` | `5.684` (`+0.09%`) | `0.00013` | `0.984 / 1.000` | `1.000` | `64/64` | — |
| **27B `full-dec1`** | `1024` (`64`) | `16` / `none` | `3.969` | `3.986` (`+0.44%`) | `0.03607` | `0.948 / 0.999` | `0.696` | `118/128` | `12.88` |
| **27B `dec60`** | `1024` (`64`) | `16` / `mean` | `4.035` | **`4.027` (`-0.19%`)** | `0.03399` | `0.959 / 0.997` | `0.696` | `23/128` (`div@14`) | **`13.72`** |
| **27B `dec56`** | `1024` (`64`) | `16` / `mean` | `4.195` | **`4.171` (`-0.57%`)** | `0.03761` | `0.956 / 0.998` | `0.696` | `126/128` (`div@27`) | **`14.65`** |

Closed-loop RecGen re-evaluation confirmed the moving-target phenomenon predicted in Section 5.3: on 27B (`dec56`/`dec60`), offline regression reduced `E_rec` from `448.8 -> 145.8` while true closed-loop `E_rec` settled at `315.2` (still `-29.8%` below prior, and slightly *improved* end-to-end `val_dev` PPL: `6.869 -> 6.857` on `dec56`, `6.563 -> 6.538` on `dec60`).

---

## 5. P1 — Real Nonlinear Macro-Block Compilation (`P2-G3`, `P2-G5`)

### 5.1 Mechanism: Per-Channel Validation-Selected Dual-Ridge SwiGLU Absorption
In `src/conversion/block_compile.zig`, removing layer(s) $L_k$ (or a contiguous macro-block $L_{a..b}$) compiles the accumulated residual $\Delta_B = h_{\text{out}} - h_{\text{mid,prev}}$ into the retained predecessor's existing SwiGLU output projection $W_{\text{down}}$ using its live nonlinear hidden basis $\phi \in \mathbb{R}^{n \times d_{\text{ff}}}$ via the exact dual solve:
$$
W^* = W_0 + (Y - \Phi W_0^\top - H_{\text{mid}})^\top (\Phi \Phi^\top + \lambda I)^{-1} \Phi.
$$
**Critical discovery on Qwen residual outliers:** A single scalar $\lambda$ across all $D$ channels lets a handful of extreme outlier channels dominate Frobenius MSE and inject noise into small-norm semantic channels amplified by RMSNorm (causing 0.8B `L9,12` scalar-$\lambda$ PPL to rise slightly despite `-30%` hidden MSE). Switching to **per-channel validation $\lambda_c^* \in \{10^{-3}..10^2, \infty\}$** (with exact prior fallback $\lambda_c = \infty$ per channel) solved this cleanly, reducing **both** hidden commutation error and standalone PPL across 0.8B and 27B.

### 5.2 Qwen3.8-27B Depth-Reduction Pareto Frontier (`val_dev`, `T=256`, `4×256` fit subset)

| `dec[1]` Depth | Removed Layers (GDN + FULL) | $L_{\mathrm{eff}}$ vs 64 | `raw_deletion` PPL ($\Delta$) | `compiled` PPL ($\Delta$) | PPL Loss Reduction | `raw -> comp` `val_comm` |
|---:|---|---:|---:|---:|---:|---:|
| `60/64` (`-6.25%`) | `L12–15` (3+1 contiguous macro-block) | `61.75` (`-3.5%`) | `5.189` (`-0.16%`) | `5.189` (`-0.18%`) | `comm -14.9%` | `0.0449 -> 0.0382` |
| `60/64` (`-6.25%`) | `L9,11,13,15` (2+2 non-adjacent) | `61.75` (`-3.5%`) | `5.211` (`+0.26%`) | `5.072` (`-2.42%`*) | `comm -31.9%` | `0.0598 -> 0.0407` |
| **`56/64` (`-12.5%`)** | **`L5,9,11,13,15,17,30,32` (6+2)** | **`57.75` (`-9.8%`)** | `5.751` (`+10.63%`) | **`5.263` (`+1.26%`)** | **8.4×** | `0.1075 -> 0.0850` |
| `56/64` (`-12.5%`) | `L1,3,5,9,11,13,15,17` (5+3, hits `L1,L3`) | `57.75` (`-9.8%`) | `18.201` (`+250.15%`) | `6.048` (`+16.36%`) | **15.3×** | `0.6320 -> 0.2751` |
| `52/64` (`-18.75%`) | `L5,7,9..17,29,31,33,45,47` (7+5) | `53.75` (`-16.0%`) | `6.859` (`+31.96%`) | `5.836` (`+12.28%`) | **2.6×** | `0.1925 -> 0.1304` |
| `44/64` (`-31.25%`) | 20 layers (13+7, Phase I depth) | `45.75` (`-28.5%`) | `33.929` (`+552.75%`) | **`7.686` (`+47.86%`)** | **11.5× (33.8× vs Phase I `90.52`)** | `0.6238 -> 0.2490` |

*\*Note: `standalone_val_ppl` above is measured on the 4-window validation subset used for per-channel $\lambda_c^*$ selection; full 16-window `val_dev` (`8,176` targets) and completely untouched `val_test` (`Section 8`) provide unbiased generalization metrics.*

On **Qwen3.5-0.8B** (`24L`), removing `L12` (`dec1=23/24`) improved standalone PPL from `13.996` (`+8.55%`, `comm=0.0269`) to `13.747` (`+6.63%`, `comm=0.0184`, `cos=0.9908`), and full PHOTON on `12,264` `val_dev` targets achieved `18.047` (`+6.54%` vs native BF16 `16.939`). Deeper pruning (`20/24`) improved raw deletion `+87.00% -> +58.79%`, showing that 0.8B's 24-layer backbone has substantially less depth redundancy than 27B's 64-layer backbone.

---

## 6. P1 — Compact-WY GDN Lifting & Causal Transition Predictors (`P2-G4`)

Phase II fixed both methodological bugs identified in Phase I's GDN probe:
1. Rolling SSM states now **reset at every calibration and validation window boundary**.
2. Naive 4× mean-pooling baselines are now **matched per head** across early, middle, and late layers, stratified by decay rate (longest-memory, median, fastest-decay heads), over 64-chunk (`T=256`) closed-loop rollouts.

- **Exact Compact-WY CPU/Metal Parity:** `out_rel_l2 = 7.6e-8..2.8e-7` (0.8B `L0/L12/L22`) and `1.37e-8..1.02e-7` (27B `L0/L32/L62`). Exact Compact-WY is already active in `MetalSession` prefill (`use_wy_prefill = true`).
- **Feature Dimension & Family Sweep (`d_z ∈ {8, 32, 64, 128}`, `mean_proj` vs `pos_concat_proj`):**
  - **0.8B (`p2_g4_08b_val`):** `pos_concat_proj (d_z=128)` strongly outperforms matched naive pooling on early/mid long-memory heads (`L0 H8`: `0.753 -> 0.347`, `cos=0.938`, `2.17×`; `L0 H9`: `0.751 -> 0.286`, `cos=0.959`, `2.63×`; `L12 H13`: `0.792 -> 0.462`) and fast-decay `L0 H3` (`1.499 -> 0.751`), while mid/late fast heads (`L12 H6`, `L22 H8`) remain difficult (`~0.77–0.83`).
  - **27B (`p2_g4_27b_val`):** `L0` beats matched naive across all 3 heads (`H7`: `0.598 -> 0.467`, `H23`: `0.535 -> 0.421`, `H32`: `1.695 -> 0.591`, **`2.87×`**), and `L62 H20` (fast-decay) improves (`0.789 -> 0.509`). However, deeper long/mid heads (`L32 H14/H10`, `L62 H23/H32`) perform worse under linear WY factor prediction than native nonlinear coarse GDN layers — an honest finding explaining why we retained native GDN layers inside `enc[2]`/`dec[2]` rather than replacing them with linear predictors.

---

## 7. P2 — Metal 4-Region One-Softmax Coarse Background & UMA Memory Accounting (`P2-G6`, `P2-G7`)

### 7.1 Implementation & Parity
- Added `summarize_kv_blocks_f32` (post-RoPE KV block mean summarizer for both contiguous prefill and SWA ring eviction) and `causal_sdpa_swa_recall_bg_f32` (4-region one-softmax fusing `[k_pref | k_recall | k_ring | k_bg]` with `bg_log_w[b] = log(B)` for unrefined blocks and `-1e30` skip for `resident_recall_blocks`) in `kernels/photon_ops.metal`, `src/metal/photon_kernels.zig`, and `src/metal/photon_runtime.zig`.
- Opt-in via `SessionConfig.one_softmax_bg_mode = .mean` (`--one-softmax-bg mean`); default `.none` preserves 100% bit-exact legacy behavior and zero overhead.
- `AWSP-P2-G6` verified on Apple M5 Max: `summarize_kv_blocks_f32` `rel_l2 <= 1e-6`, all-refined 4-region vs 3-region `rel_l2 <= 1e-6`, mixed selective recall + unrefined coarse mean vs FP64 CPU `rel_l2 <= 1e-5`, zero double-counting, zero leaks.

### 7.2 Real-Model Ablation & Complete UMA Memory Accounting

| Model & Split | Horizon | `K` | `bg=none` PPL | `bg=mean` PPL ($\Delta$) | `bg` Dispatches / Chunks | Decode (`none` / `mean`) | Weights | SWA KV | Recall KV | `bg` KV | Indexer | GDN State | Enc KV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.8B `full-dec1`** (`val_test`) | `4096` | `0` | `19.454` | **`17.590`** (`-1.864`) | `24,096` / `3.04M` | `210.5` / `188.7 tok/s` | `2182 MB` | `12.1 MB` | `0.0 MB` | `24.9 MB` | `0.00 MB` | `19.7 MB` | `4.1 MB` |
| **0.8B `full-dec1`** (`val_test`) | `4096` | `4` | `18.557` | **`18.084`** (`-0.473`) | `23,712` / `2.94M` | `194.8` / `177.4 tok/s` | `2182 MB` | `12.1 MB` | `6.0 MB` | `24.9 MB` | `0.14 MB` | `19.7 MB` | `4.1 MB` |
| **0.8B `dec23`** (`val_test`) | `4096` | `0` | `20.152` | **`18.416`** (`-1.736`) | `24,096` / `3.04M` | **`221.0`** / `192.1 tok/s` | `2152 MB` | `11.6 MB` | `0.0 MB` | `23.9 MB` | `0.00 MB` | `18.6 MB` | `4.1 MB` |
| **27B `full-dec1`** (`val_dev`) | `1024` | `0` | `4.239` | **`4.157`** (`-0.082`) | `15,104` / `453K` | `14.29` / `14.22 tok/s` | `37994 MB` | `64.5 MB` | `0.0 MB` | `65.0 MB` | `0.00 MB` | `151.5 MB` | `12.0 MB` |
| **27B `full-dec1`** (`val_dev`) | `1024` | `4` | `4.145` | **`4.100`** (`-0.045`) | `14,080` / `394K` | `13.38` / `13.35 tok/s` | `37994 MB` | `64.5 MB` | `32.0 MB` | `65.0 MB` | `0.06 MB` | `151.5 MB` | `12.0 MB` |
| **27B `dec60`** (`val_test`) | `1024` | `0` | `5.346` | **`5.249`** (`-0.097`) | `14,160` / `425K` | `15.26` / `15.18 tok/s` | `36541 MB` | `60.5 MB` | `0.0 MB` | `60.9 MB` | `0.00 MB` | `142.0 MB` | `12.0 MB` |
| **27B `dec56`** (`val_test`) | `1024` | `0` | `5.402` | **`5.280`** (`-0.122`) | `13,216` / `396K` | **`16.29`** / **`16.21 tok/s`** | `35088 MB` | `56.4 MB` | `0.0 MB` | `56.9 MB` | `0.00 MB` | `132.6 MB` | `12.0 MB` |

*Honest memory accounting:* `bg_summary_kv` currently allocates across all `dec[1]` layer indices (`65.0 MB` for 27B at `max_ctx=2048`), though only the 16 (or 15/14) full-attention layers populate it — compacting by full-attention layer mask would cut `bg_summary_kv` and `swa_kv` by 4× (`~16 MB` each). Raw token history for sparse recall stays on CPU (`4 B/tok`, `16 KB` at `T=4096`) and raw KV is **not** retained in UMA (recalled blocks are rematerialized on demand into the bounded `recall_kv` scratch).

---

## 8. P2-G8 — Frozen One-Shot Confirmation on Untouched `val_test` & Capabilities

### 8.1 Qwen3.5-0.8B (`val_test`, `sha=75c96a211abf`, `H=1024` & `H=4096`)
- **Native HINT8 (`qwen35-0.8b-hint8.rfrt`):** `H=1024`: `ppl=9.464` (`232.9 tok/s`); `H=4096`: `ppl=11.836` (`200.3 tok/s`).
- **Phase I `full-dec1` (`24/24`):** `H=1024, K=16`: `ppl=10.580` (`+11.8%`, `168.2 tok/s`); `H=4096, K=0 bg=mean`: `17.590` (`188.7 tok/s`), `K=0 bg=none`: `19.454` (`210.5 tok/s`, **`+5.1%` faster than Native HINT8**), `K=16`: `15.747` (`+33.0%`).
- **Phase II `dec23` (`23/24`, `-31.2M` params):** `H=1024, K=16`: `ppl=11.378` (`178.1 tok/s`, `+5.8%` faster than `full-dec1`); `H=4096, K=0 bg=none`: `20.152` (**`221.0 tok/s`, `+10.4%` faster than Native HINT8**); `H=4096, K=1 bg=mean`: `18.078` (matching `full-dec1`'s `18.081` while faster `188.9` vs `183.4 tok/s`).

### 8.2 Qwen3.8-27B (`val_test`, `sha=75c96a211abf`, `H=1024`)
See Executive Summary table (Section 1). Full `K ∈ {0, 1, 4, 16} × bg ∈ {none, mean}` measurements are recorded in `phase2_ledger.jsonl` under `run_id ∈ {p2_g8_27b_ctrl_test, p2_g8_27b_dec60_test, p2_g8_27b_dec56_test}`.

### 8.3 Capability & Multi-Needle Stress Suite (`17` Tasks, `RecGen`, `lower_disp = 0`)

| Model | Total | Multi-Needle (`K=4, elig=28..34`) | Math (`4`) | IFEval (`3`) | Code (`2`) | Factual (`4`) | Short Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **0.8B `full-dec1`** | `9/17` | `0/4` | `2/4` | `2/3` | `2/2` | `3/4` | ~`275` |
| **0.8B `dec23`** | `7/17` | `0/4` | `0/4` | `2/3` | `2/2` | `3/4` | `289` |
| **27B `full-dec1`** | `9/17` | `0/4` | `2/4` | `2/3` | `2/2` | `3/4` | ~`14.6` |
| **27B `dec60` (macro-block)** | **`9/17`** | `0/4` | `2/4` | `2/3` | `2/2` | `3/4` | **`15.5`** |
| **27B `dec56` (8L compiled)** | **`10/17`** | `0/4` | `2/4` | **`3/3`** | `2/2` | `3/4` | **`16.5`** |

*Note on test harnesses:* `fact_water` checks ASCII `"H2O"` while Qwen3.5/3.8 outputs Unicode `"H₂O"`, and `gsm_change` truncates CoT at `96` tokens (`max_new_tokens`); both apply identically across all tested models. Multi-needle (`0/4` at `K=4` with 2 distractors and `28..34` eligible blocks) is a genuine limitation of zero-gradient Lightning Indexer pullback.

---

## 9. Reproducible Commands

```sh
# 1. Automated regression & Metal parity test suites (AWSP-P2-G6 runs on Apple Silicon Metal GPU)
zig build test -Dtest-filter=AWSP --summary all
zig build test -Dtest-filter=AWSP-P2-G6 --summary all
zig build test -Dtest-filter=wsp --summary all
zig build test -Dtest-filter=HETERO --summary all

# 2. P2-G0/G1 Disjoint evaluation & hierarchy ablation (Qwen3.8-27B, val_dev)
zig build convert -Doptimize=ReleaseFast -- --phase2-mode g0_g1 \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2-full \
  --native-hint8-rfrt zig-out/models/qwen38-27b-official-hint8.rfrt \
  --no-bos-sink-conv1 --seq-len 512 --eval-windows 16 --wsp-cal-tokens 2048 \
  --run-id p2_g0g1_27b_val --ledger-out docs/experiments/wsp/phase2_ledger.jsonl

# 3. P2-G3 64-layer compilability profile (Qwen3.8-27B)
zig build convert -Doptimize=ReleaseFast -- --phase2-mode g3_g5 \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2-full \
  --seq-len 256 --wsp-cal-tokens 1024 --profile-layers --no-build-photon \
  --run-id p2_g3_27b_profile --ledger-out docs/experiments/wsp/phase2_ledger.jsonl

# 4. P2-G5/G7 Compile & export reduced-depth Qwen3.8-27B PHOTON checkpoints
# (a) Contiguous 4-layer macro-block (dec1=60/64, L_eff=61.75)
zig build convert -Doptimize=ReleaseFast -- --phase2-mode g3_g5 \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2-full \
  --no-bos-sink-conv1 --seq-len 512 --eval-windows 16 --wsp-cal-tokens 2048 \
  --prune-layers 12,13,14,15 --compile-mode absorb_and_heal_next --compile-recgen --max-context 4096 \
  --export-rfrt zig-out/models/exp-wsp-p2-qwen38-27b-dec60-macroblock-hint8pc.rfrt \
  --run-id p2_g5_27b_dec60_macroblock --ledger-out docs/experiments/wsp/phase2_ledger.jsonl

# (b) 8-layer reduced backbone (dec1=56/64, L_eff=57.75)
zig build convert -Doptimize=ReleaseFast -- --phase2-mode g3_g5 \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2-full \
  --no-bos-sink-conv1 --seq-len 512 --eval-windows 16 --wsp-cal-tokens 2048 \
  --prune-layers 5,9,11,13,15,17,30,32 --compile-mode absorb_prev_wdown --compile-recgen --max-context 4096 \
  --export-rfrt zig-out/models/exp-wsp-p2-qwen38-27b-dec56-compiled-hint8pc.rfrt \
  --run-id p2_g5_27b_dec56_compiled --ledger-out docs/experiments/wsp/phase2_ledger.jsonl

# 5. P2-G2 Forced-token RecGen + capabilities & P2-G6/G8 Untouched val_test confirmation
zig build convert -Doptimize=ReleaseFast -- --phase2-mode g2 \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2-full \
  --phase2-rfrt zig-out/models/exp-wsp-p2-qwen38-27b-dec56-compiled-hint8pc.rfrt \
  --sparse-recall-k 16 --one-softmax-bg mean --recgen-horizons 64,256,1024 --max-context 2048 \
  --run-id p2_g2_27b_dec56_val --ledger-out docs/experiments/wsp/phase2_ledger.jsonl

zig build convert -Doptimize=ReleaseFast -- --phase2-mode g6 --use-test-split \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2-full \
  --phase2-rfrt zig-out/models/exp-wsp-p2-qwen38-27b-dec56-compiled-hint8pc.rfrt \
  --recgen-horizons 1024 --max-context 2048 \
  --run-id p2_g8_27b_dec56_test --ledger-out docs/experiments/wsp/phase2_ledger.jsonl
```

---

## 10. Open Issues & Phase III Recommendations

1. **Port Native Fused W8A8 / INT8-NAX Decode & Prefill Kernels to PHOTON `MetalSession`:** `dec56` already runs `16.29 tok/s` (`+13.8%` over `full-dec1`) on PHOTON's unoptimized decode path vs Native HINT8's `18.53 tok/s`; porting native Qwen3.8's fused W8A8 kernels should push `dec56` RecGen **strictly past native 27B non-speculative throughput** even at short contexts.
2. **Compact `swa_kv` and `bg_summary_kv` to Full-Attention Layers Only:** Cuts both caches by **4×** on heterogeneous 3:1 GDN:Full models (`65 MB -> 16 MB` on 27B at `max_ctx=2048`).
3. **Analytical Sparse-Routing & Attention-Key Calibration:** Multi-needle stress testing (`0/4` at `K=4`, `elig=28..34`) shows that single-layer pullback of `L59` attention heads is insufficient for high-precision retrieval past `W`. Multi-layer aggregated attention-key pullback (combining retrieval heads across `L35, L47, L55, L59`) or closed-form key-mean query matching against `bg_summary_kv` directly is a promising gradient-free next step.
4. **Deeper Macro-Block Compression Beyond `56/64`:** Combining per-channel SwiGLU compilation with low-rank residual feature expansion (e.g., conditioning `w_down` on coarse prefix $z_c$ alongside $\phi$) may push `dec1=48/64` (`-25%`) under `+5%` without gradient descent. If still insufficient beyond `25%` depth removal, lightweight gradient-based fine-tuning remains a clearly separated fallback hypothesis outside this strictly gradient-free study.
