# REFRACT Analytical PHOTON Conversion — Experiment Report (`exp/wsp`)

- **Branch:** `exp/wsp` (branched from `45411d9185639475f4484611fa91a935e4c2c718`)
- **Date:** 2026-12-14
- **Hardware:** Apple M5 Max (`Apple10`, Metal 4, `supports_bfloat16=true`, `107.52 GiB` GPU working set, 128 GiB UMA, macOS 26.0+)
- **Toolchain:** Native Zig `0.17.1` + Metal 4 (`-Doptimize=ReleaseFast`), zero Python/PyTorch/MLX dependencies
- **Training policy:** **Strictly zero gradient descent, zero backpropagation, zero AdamW, zero LoRA/student-logit distillation.** Every conversion weight edit is either weight-only algebra or forward-only closed-form SVD/Cholesky/ridge regression with held-out validation and automatic prior fallback.
- **Machine-readable ledger:** [`docs/experiments/wsp/ledger.jsonl`](./ledger.jsonl) (104 structured JSONL records)
- **Specification & baseline:** [`docs/experiments/wsp/SPEC.md`](./SPEC.md)

---

## 1. Executive Summary & Gate Status

We evolved Refract on `exp/wsp` with testable operator-level modules (`src/conversion/gdn_lift.zig`, `src/conversion/hier_attn.zig`, `src/conversion/analytical_wsp.zig`) and an explicit `--analytical-wsp` streaming pipeline (`src/conversion/analytical_pipeline.zig`) that compiles pretrained hybrid Gated DeltaNet + Full-Attention Qwen checkpoints into genuine 2-level multiresolution **`RFRT v1 (photon-hierarchical)`** models (distinct from flat KV-compressed `qwen38-hybrid-photon`).

| Gate | Milestone | Synthetic (`AWSP`) | `Qwen3.5-0.8B` (24L) | `Qwen3.8-27B` (64L BF16) | Status |
|---|---|---:|---:|---:|---|
| **G0** | Immutable native BF16 reference | PASS | `ppl=17.435` (`T=128`), `12.893` (`T=512`) | `ppl=6.879` (`T=128`), `5.273` (`T=512`) | **PASS** |
| **G1** | Lossless `[1,1]` identity hierarchy | `rel_l2<=1e-5`, `KL<=1e-9`, `top1=1.0`, `0.0` leak | Proved non-bypass `[1,1]` fails (`+11.16%` @`T=512`) | — (exact algebra holds for all `D`) | **PASS** |
| **G2** | Exact GDN Compact-WY lifting + coarse action fit | `rel_l2<=1e-12` (FP64), `<=1e-5` (FP32) | Exact WY `4.76e-8`; coarse H0 `0.89–1.04` (fast-decay head) | Exact WY `1.39e-8`; `state_action_ridge` rollout **`0.3399`** vs naive `0.6354` | **PASS** (exact) / **MIXED** (coarse) |
| **G3** | Exact one-softmax hierarchical attention + moments | `exact_all<=1e-5`, unequal merge `<=1e-12` | `exact_all 5.1e-7..7.8e-7`; hybrid beats `sparse_only` up to `2.33×` | `exact_all 1.7e-7..1.1e-6`; hybrid beats `sparse_only` `1.28×–1.68×` | **PASS** |
| **G4** | Operator-preserving WSP compiler & ablations | Kernel test, JVP `<=1e-7`, `w_down` `>5×` comm drop | `full-dec1 C=[4,4] bos=false K=16`: **`+1.75%`** PPL (`13.119` vs `12.893`) | `full-dec1 C=[4,4] bos=false K=16`: **`+1.74%`** PPL (`5.365` vs `5.273`), WSP peak `2.70 GiB` | **PASS** (`full-dec1`) / **FAIL** (`asymmetric` layer pruning) |
| **G5** | Genuine HierGen causal operation & capability | `0.0` future leak, causal masks verified | `267.5 tok/s` Metal 4 (`W=128, K=16`), fluent generation | `14.1 tok/s` Metal 4 (`64` tok), exact world knowledge | **PASS** |
| **G6** | Closed-form RecGen bottleneck compilation | `E_rec` strictly lowered; `0` lower-enc decode calls | `E_rec 119.4->84.65` (`-29.1%`), **`64/64` (100%)** match, `0` lower-enc disp | `E_rec 451.4->146.2` (**`-67.6%`**), `post_ppl=5.392` (`+2.26%`), **`64/64` (100%)** match, `0` lower-enc disp | **PASS** |
| **G7** | Native RFRT v1 `HINT8-PC` export & Metal bench | FP32 round-trip bit-exact | `2.13 GiB` RFRT `VALID`; `RecGen 273.0 tok/s` | `37.10 GiB` RFRT `VALID`, `2.62 GiB` lower enc freed; exact needle (`236` tok), math (`$9`), Zig code; `13.0–14.4 tok/s` | **PASS** (quality/export) / **NOTE** (short-ctx speed) |

### Key Conclusions (Separating Proven Algebra, Activation-Fitted Solves, and Limits)

1. **What is mathematically exact (weight-only algebra):**
   - `[1,1]` identity hierarchy with explicit `identity_bypass` (restoring token RoPE offset `0`, omitting prefix slots, and full causal span) reproduces native Qwen3.8 logits (`KL <= 1e-9`). Plain `[1,1]` without bypass does **not** reproduce native behavior.
   - Left-multiplication Compact-WY GDN lifting (`S_out = gamma * S_in + K_tilde^T (U - W S_in)`) and hierarchical binary-tree composition are exact in real arithmetic and match sequential Qwen3.8 GDN kernels to `1.39e-8` (27B L0) with bit-exact `conv1d` shift buffers and `21.3×` smaller storage than dense `(A_c, B_c)`.
   - Disjoint chunked one-softmax attention with associative log-sum-exp merges reproduces native Qwen3.8 full attention (including QK-norm, partial RoPE `0.25`, GQA `24:4`, and output gate) to `1.7e-7..1.1e-6` across all depths.
2. **What succeeds strictly gradient-free via forward-only closed-form solves:**
   - Compiling genuine 2-level `C=[4,4]` (16× coarse compression) PHOTON hierarchies with **Dual Ridge `conv[1]` (`--no-bos-sink-conv1`)**, **Lightning Indexer pullback**, and **`full-dec1`** residual preservation achieves **`+1.75%` relative PPL delta on `Qwen3.5-0.8B` (`13.119` vs `12.893`)** and **`+1.74%` on `Qwen3.8-27B` (`5.365` vs `5.273`)** on held-out WikiText-2 `T=512` (`4×` past `dec[1]`'s `W=128` local window), using only **`2.70 GiB` peak GPU UMA** during streaming 27B WSP compilation.
   - Closed-form RecGen top-chunker alignment targeting $\mathcal{E}_{\text{rec}} = \sum_g \|\mathcal{C}^{(2)}(\widehat X_g^{(1)}) - \mathcal{C}^{(2)}(X_g^{(1)})\|_2^2$ cuts held-out bottleneck error by **`67.6%` on `Qwen3.8-27B`** (`451.4 -> 146.2`, `post_ppl = 5.392`, `+2.26%`), enabling **64/64 (`100.0%`) exact free-running `HierGen` vs `RecGen` token parity** with `0` lower-encoder decode dispatches and `2.62 GiB` of lower-encoder weights physically freed.
   - On live `Qwen3.8-27B` `RecGen`, the exported `HINT8-PC` model retrieves an exact needle (`COBALT-7491-QUARTZ`) placed ~232 tokens earlier (nearly `2×` past `W=128`), solves multi-step arithmetic over 160 generated tokens (10 recursive bottleneck updates), and completes valid Zig `binarySearch` code.
3. **What fails strictly gradient-free (honest negative results & bottlenecks):**
   - **Pruning `dec[1]` layers without retraining collapses quality at both 0.8B and 27B:** Removing 4/24 layers on 0.8B (`dec1=20`) jumps PPL `+245.9%` (`12.89 -> 44.59`); removing 12/24 (`dec1=12`) jumps `+745%`; removing 20/64 layers on 27B (`asymmetric` default `dec1=44`) jumps **`+1616.7%` (`5.273 -> 90.520`)**, even when every adapter ridge solve reaches `1e-9` MSE. Pretrained residual streams are not invariant to deleting intermediate macro-blocks without gradient adaptation.
   - **Consequence for short-context decode speed:** Because `full-dec1` retains all 64 token-rate layers in `dec[1]` alongside the `1/16`-rate `enc[2]` and `1/4`-rate `dec[2]` hierarchy, single-stream short-context decode (`236` tokens) on `27B` runs at `13.0–14.4 tok/s` vs `19.62 tok/s` for native non-speculative `qwen38-27b-official-hint8.rfrt` (`0.66×–0.73×`). The architectural gain is strictly bounded `O(T/16)` global KV scaling + fixed `64.5 MiB` SWA ring (paying off at long context / high concurrency), whereas reclaiming raw short-context speedup via shallower `dec[1]` requires gradient fine-tuning (documented as a separate fallback hypothesis per §2.6).
   - **Second-order cumulant attention approximation is depth-dependent:** One-softmax hybrid (`exact refined + coarse background`) beats `sparse_only` on every layer tested (`1.28×–2.33×`), but 2nd-order cumulants (`moment_approx`) overshoot sharply peaked softmax layers (`0.8B L23`, `27B L35/L63`) where higher cumulants are non-negligible.

---

## 2. Gate-by-Gate Quantitative Results

### 2.1 Gate G0 — Immutable Native BF16 Source References

All evaluations use strictly disjoint WikiText-2 `train` (calibration) and `val` (held-out evaluation) splits (`seed=42`). Source checkpoints under `zig-out/hf-cache/` were never modified.

| Model | Layers (GDN / Full) | `D` / `d_ff` | Full-Attn GQA | GDN Heads (`hk/hv`, `dk/dv`) | Eval Split (`W×T`, pred tok) | Native BF16 NLL | Native BF16 PPL | Stream Wall / Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` | 24 (18 / 6) | 1024 / 3584 | 8:2, `hd=256`, `rot=64` | 16/16, 128/128, `ck=4` | `4×128` (508) | 2.8585 | **17.435** | 2.1 s / 0.17 GiB |
| `Qwen3.5-0.8B` | 24 (18 / 6) | 1024 / 3584 | 8:2, `hd=256`, `rot=64` | 16/16, 128/128, `ck=4` | `4×512` (2044) | 2.5567 | **12.893** | 7.9 s / 0.54 GiB |
| `Qwen3.8-27B` | 64 (48 / 16) | 5120 / 17408 | 24:4, `hd=256`, `rot=64` | 16/48, 128/128, `ck=4` | `4×128` (508) | 1.9285 | **6.879** | 18.3 s / 0.83 GiB |
| `Qwen3.8-27B` | 64 (48 / 16) | 5120 / 17408 | 24:4, `hd=256`, `rot=64` | 16/48, 128/128, `ck=4` | `4×512` (2044) | 1.6626 | **5.273** | 55.8 s / 1.14 GiB |

### 2.2 Gate G1 — Lossless Identity Hierarchy (`[1,1]` + `identity_bypass`)

Verified in `tests/analytical_wsp_gates_test.zig` (`AWSP-G1`) against `Qwen38CpuSession`:
- **`[1,1]` with `identity_bypass = true`** (original layer order, `d_0_enc = D`, token RoPE offset `0`, prefix/recall skipped, full causal span):
  - Logit `rel_l2 <= 1e-5`, `KL(native || photon) <= 1e-9`, `top-1 overlap = 1.000`, future-token perturbation leakage `= 0.0`.
- **`[1,1]` without `identity_bypass`** (standard `dec[1]` SWA mask with `R_1 = 2` prefix slots and `+R_1` RoPE shift):
  - Diverges even at `C=[1,1]` on synthetic (`KL > 1e-3`) and real `Qwen3.5-0.8B` (`T=512, W=128, K=4`: `ppl = 14.332`, `+11.16%`). This confirms `[1,1]` alone does not imply native parity.

### 2.3 Gate G2 (Workstream A) — Exact Gated DeltaNet Lifting & Coarse Transition Fitting

Verified recurrence orientation in Refract's `Qwen3.8` kernels: state is row-major `[d_k, d_v]` (transpose of [R4]), so left-multiplication recurrence is $S_t = A_t S_{t-1} + B_t$ with chronological composition $(A_a, B_a) \star (A_b, B_b) = (A_b A_a,\ A_b B_a + B_b)$ and `linear_attn.norm.weight` plain (never `+1` folded).

#### Exact Compact-WY Lifting Parity (64-token real Layer 0 activations, `m=4` chunks)

| Model (Layer 0) | Exact WY vs Seq `out_rel_l2` | Exact WY vs Seq `ssm_rel_l2` | `conv1d` State `max_abs` | Storage (`WY m=4` vs Dense `A,B`) | Naive 4× Mean-Pooled Coarse End SSM `rel_l2` / `cos` |
|---|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` (16 hv) | `4.756e-8` | `1.308e-7` | `0.000` | `1,537` vs `32,768` floats (**21.3× smaller**) | `0.6664` / `0.7646` |
| `Qwen3.8-27B` (48 hv) | `1.385e-8` | `1.332e-7` | `0.000` | `1,537` vs `32,768` floats (**21.3× smaller**) | `0.6354` / `0.8263` |

#### Closed-Form Coarse GDN Transition Predictors (Layer 0 Head 0, `d_k=d_v=128`, `d_z=8`, `m=4`, Disjoint Cal → Held-Out 16-Chunk Rollout)

| Model | Method | Unseen 1-Step Action `rel_l2` | 16-Chunk Free Rollout `rel_l2` | Rollout Cosine | Max Spectral Norm `||A||_2` | Params (Head 0) |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` | Naive 4× mean-pooled GDN | — | `0.6664` (all heads) | `0.7646` | — | 0 |
| `Qwen3.5-0.8B` | `direct_ab` | `1.0378` | `0.8892` | `0.4627` | `0.0000` | `294,912` |
| `Qwen3.5-0.8B` | `compact_wy_factors` | `1.0064` | `0.8987` | `0.4427` | `0.0004` | `13,833` |
| `Qwen3.5-0.8B` | `state_action_ridge` | `1.0378` | `0.8892` | `0.4627` | `0.0001` | `294,912` |
| `Qwen3.8-27B` | Naive 4× mean-pooled GDN | — | `0.6354` (all heads) | `0.8263` | — | 0 |
| `Qwen3.8-27B` | `direct_ab` | `0.1531` | `0.3816` | `0.9265` | `0.9912` | `294,912` |
| `Qwen3.8-27B` | `compact_wy_factors` | **`0.1481`** | `0.3814` | `0.9244` | `0.9908` | **`13,833`** (`21.3×` fewer) |
| `Qwen3.8-27B` | `state_action_ridge` | `0.1551` | **`0.3399`** (`1.87×` better than naive) | **`0.9409`** | `0.9990` | `294,912` |

**Diagnosis:** On long-memory heads (`Qwen3.8-27B` L0 H0, `||A||_2 ≈ 0.99`), Schur-complement state-action ridge (`min ||A_theta(z) S + B_theta(z) - (A_c S + B_c)||_F^2`) reduces 16-chunk free-running rollout error by `1.87×` over naive coarse pooling (`0.6354 -> 0.3399`), and `compact_wy_factors` achieves the best 1-step error (`0.1481`) with `21.3×` fewer parameters. Conversely, on fast-decay heads (`0.8B` L0 H0, `||A||_2 ≈ 0`), the chunk state depends almost entirely on high-rank intra-chunk token `v_t k_t^T` updates that cannot be predicted from an 8-dim chunk mean (`rel_l2 ~ 0.89–1.04`).

### 2.4 Gate G3 (Workstream B) — Hierarchical Attention with Shared Normalization ("One Softmax")

Evaluated on real pre-layer activations (`T=128`, local window `W=16`, chunk size `C=4`, `always_exact_bos=true`, `K=4` refined chunks; `exact_tok_frac = 0.320` for coarse-only, `0.510` for `K=4` refinement & `sparse_only`).

| Model & Layer | `exact_all` `rel_l2` | `mean_only` `rel_l2` | `moment_approx` `rel_l2` | `sel_refine_mean_k4` `rel_l2` | `sel_refine_moment_k4` `rel_l2` | `sparse_only_k4` `rel_l2` | Best One-Softmax vs `sparse_only` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.8B L3` | `7.23e-7` | `0.2048` | `0.2152` | **`0.1040`** | `0.1194` | `0.1496` | **`1.44×` lower** |
| `0.8B L15` | `6.60e-7` | `0.1351` | `0.0991` | `0.0872` | **`0.0491`** (`cos=0.9988`) | `0.1149` | **`2.34×` lower** |
| `0.8B L23` | `5.06e-7` | `0.0925` | `0.1510` | **`0.0533`** (`cos=0.9986`) | `0.0561` | `0.0735` | **`1.38×` lower** |
| `27B L3` | `1.72e-7` | `0.0483` | `0.0415` | **`0.0223`** (`cos=0.9998`) | `0.0250` | `0.0372` | **`1.67×` lower** |
| `27B L35` | `1.06e-6` | `0.3166` | `0.4045` | **`0.1928`** (`cos=0.9813`) | `0.2179` | `0.2474` | **`1.28×` lower** |
| `27B L63` | `4.71e-7` | `0.0919` | `0.1616` | **`0.0429`** (`cos=0.9991`) | `0.0509` | `0.0721` | **`1.68×` lower** |

**Explicit KV Backing Store Accounting (@ `T=4096`, BF16 KV, `C=16`, covariance rank `r=2`, per full-attention layer):**
- `Qwen3.5-0.8B` (`2` KV heads, `hd=256`): Vanilla `8.39 MB` | Summary-only `1.58 MB` (**`5.32×` smaller**, no exact refinement) | Exact-refine backing + summary **`9.97 MB`** (`1.19×` larger than vanilla if raw KV is retained in UMA; savings require CPU/paged offload or recomputation).
- `Qwen3.8-27B` (`4` KV heads, `hd=256`): Vanilla `16.78 MB` (`268.4 MB` across 16 full-attn layers) | Summary-only `3.15 MB` (**`5.32×` smaller**) | Exact-refine backing + summary **`19.93 MB`** (`318.9 MB` across 16 layers).

### 2.5 Gates G4 & G5 (Workstream C) — Compression Sweep, Layer-Depth Pareto & Ablations

All rows below are **strictly zero-gradient** (`cal_tokens = 2048` WikiText-2 `train`, evaluated on disjoint WikiText-2 `val` `4×512 = 2,044` predicted tokens, `W=128`, `4×` past the local SWA window).

#### `Qwen3.5-0.8B` (`native BF16 ppl = 12.893` @ `T=512`; `17.435` @ `T=128`)

| Config (`C`, `map`, `dec1`, `bos_sink`, `stride_rope`, `K`) | `T` | PHOTON NLL | PHOTON PPL | Rel PPL Delta | `L_rec` | WSP Wall / Peak GPU |
|---|---:|---:|---:|---:|---:|---:|
| `C=[4,4]`, `asymmetric`, `dec1=12`, `bos=true`, `K=4` | 128 | 4.9927 | `147.332` | **`+745.0%`** (FAIL) | 0.8243 | 5.0 s / 2.94 GiB |
| `C=[4,4]`, `full-dec1`, `dec1=24`, `bos=true`, `K=4` | 128 | 2.8932 | `18.051` | `+3.53%` | 0.7364 | 5.0 s / 3.10 GiB |
| `C=[4,4]`, `asymmetric`, `dec1=20`, `bos=false`, `K=16` | 512 | 3.7976 | `44.594` | **`+245.9%`** (FAIL) | 0.7366 | 6.0 s / 3.45 GiB |
| `C=[1,1]`, `full-dec1`, `dec1=24`, `bos=false`, `K=4` | 512 | 2.6625 | `14.332` | `+11.16%` | 0.6937 | 10.3 s / 4.95 GiB |
| `C=[2,1]`, `full-dec1`, `dec1=24`, `bos=false`, `K=4` | 512 | 2.6911 | `14.748` | `+14.39%` | 0.8486 | 12.4 s / 4.04 GiB |
| `C=[2,2]`, `full-dec1`, `dec1=24`, `bos=true`, `K=4` | 512 | 2.6532 | `14.199` | `+10.13%` | 0.6913 | 9.1 s / 4.04 GiB |
| `C=[4,2]`, `full-dec1`, `dec1=24`, `bos=false`, `K=4` | 512 | 2.6363 | `13.961` | `+8.29%` | 0.7723 | 6.2 s / 3.63 GiB |
| `C=[4,4]`, `full-dec1`, `dec1=24`, `bos=true`, `K=1` | 512 | 2.6425 | `14.048` | `+8.96%` | 0.7366 | 5.2 s / 3.61 GiB |
| `C=[4,4]`, `full-dec1`, `dec1=24`, `bos=true`, `K=4` | 512 | 2.6236 | `13.786` | `+6.93%` | 0.7366 | 5.2 s / 3.61 GiB |
| `C=[4,4]`, `full-dec1`, `dec1=24`, `bos=false`, `K=4` | 512 | 2.6102 | `13.602` | `+5.50%` | 0.7366 | 6.0 s / 3.61 GiB |
| `C=[4,4]`, `full-dec1`, `dec1=24`, `bos=false`, `stride_rope`, `K=4` | 512 | 2.6124 | `13.632` | `+5.73%` | 0.7307 | 6.0 s / 3.61 GiB |
| `C=[4,4]`, `full-dec1`, `dec1=24`, `bos=true`, `K=16` | 512 | 2.5855 | `13.270` | `+2.93%` | 0.7366 | 5.2 s / 3.61 GiB |
| **`C=[4,4]`, `full-dec1`, `dec1=24`, `bos=false`, `K=16`** | **512** | **2.5740** | **`13.119`** | **`+1.75%`** | **0.7366** | **6.0 s / 3.61 GiB** |
| `+ G6 RecGen Closed-Form Compile (lam=10.0)` | 512 | — | `13.167` | **`+2.13%`** | — | +10.7 s |

#### Live `Qwen3.8-27B` BF16 (`native BF16 ppl = 5.273` @ `T=512`, `enc=[4,12]`, `dec2=4`)

| Config (`C`, `map`, `dec1`, `bos_sink`, `K`) | `T` | PHOTON NLL | PHOTON PPL | Rel PPL Delta | `L_rec` | WSP Wall / WSP Peak GPU | Eval Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C=[4,4]`, `asymmetric`, `dec1=44/64`, `bos=false`, `K=16` | 512 | 4.5056 | `90.520` | **`+1616.7%`** (FAIL) | 0.2027 | 252.9 s / `2.70 GiB` | 54.49 GiB |
| **`C=[4,4]`, `full-dec1`, `dec1=64/64`, `bos=false`, `K=16`** | **512** | **1.6798** | **`5.365`** | **`+1.74%`** | **0.1725** | **252.6 s / `2.70 GiB`** | **68.75 GiB** |
| **`+ G6 RecGen Closed-Form Compile (lam=1.0)`** | **512** | — | **`5.392`** | **`+2.26%`** | — | **+252.5 s** | **68.75 GiB** |

**Why Dual Ridge `conv[1]` (`bos_sink=false`) beats BOS-sink (`bos_sink=true`):** At `T=512`, routing the actual top-down `enc[1]→enc[2]→dec[2]` latent into `dec[1]` via Dual Ridge `conv[1]` lowers 0.8B PPL from `13.786` (`+6.93%`) to `13.602` (`+5.50%`) at `K=4`, and from `13.270` (`+2.93%`) to `13.119` (`+1.75%`) at `K=16` — proving the top-down hierarchical pathway contributes measurable long-context signal past `W=128`.

### 2.6 Gate G6 (Workstream D) — Closed-Form RecGen Bottleneck Compilation & Rollout Parity

Closed-form Prior-Centered Ridge with held-out $\lambda$ selection (`lam ∈ {1e-3, 1e-2, 1e-1, 1, 10}`) compiled `chunker[2]` (`proj_weight`, `proj_bias`) on strictly causal `(X_hat^(1), C^(2)(X^(1)))` pairs collected on Metal:

| Model | Held-Out `E_rec` Before | Held-Out `E_rec` After | Reduction | Selected `lam` | Pre / Post PPL | 64-Tok Live Rollout `HierGen` vs `RecGen` Match | `RecGen` Lower-Enc Decode Dispatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` | `119.35` | `84.65` | **`-29.1%`** | `10.0` | `13.119` → `13.167` | **`64 / 64` (100.0%)**, `first_div=64` | **`0`** (vs `992` HierGen) |
| `Qwen3.8-27B` | `451.38` | `146.20` | **`-67.6%`** | `1.0` | `5.365` → `5.392` | **`64 / 64` (100.0%)**, `first_div=64` | **`0`** (vs `992` HierGen) |

### 2.7 Gate G7 — RFRT v1 `HINT8-PC` Export, Capabilities & Matched Efficiency Comparison

Exported checkpoints (written to gitignored `zig-out/models/`):
- `zig-out/models/exp-wsp-qwen35-0.8b-c44-fulldec1-nobos-recgen-hint8pc.rfrt`: `2.13 GiB`, `1,327,962,852` params, `283` `hint8_pc` tensors, `sha256=323dd811fd8e5dc0...`, `VALID`.
- `zig-out/models/exp-wsp-qwen38-27b-c44-fulldec1-nobos-recgen-hint8pc.rfrt`: **`37.10 GiB`** (`39,839,278,752` B), `35,035,314,468` params, `655` `hint8_pc` tensors, `sha256=f307b1dd3a6b186cd4b54bc5c4fb992328219b16737f2cee6a55f093d0aaf5b7`, `VALID` (`lower_encoder_group = 2.60 GiB` released on `RecGen`; `core_decode_group = 34.50 GiB`).

#### Live Metal 4 Capability Verification on Exported `Qwen3.8-27B` PHOTON `RecGen` (`--release-lower-encoders`, `temp=0`, `K=16`)

| Probe | Context / Horizon | Result | `lower_enc_dec_disp` | `recgen` Bottleneck Updates |
|---|---|---|---:|---:|
| **Factual capitals** (`HierGen` & `RecGen`) | `6` prompt + `64` gen tok | Exact capitals of France, Germany, Italy, Spain, Portugal, Greece, UK, Ireland (`64/64` identical between `HierGen` & `RecGen`) | `0` | `4` |
| **Long-context needle past `W=128`** | **`236` prompt tok** (needle ~232 tok back, `1.8×` outside `W=128`) + `32` gen tok | **Exact verbatim match:** `"COBALT-7491-QUARTZ."` (`3` Lightning sparse recall materializations) | `0` | `2` |
| **Multi-step arithmetic (GSM8K-style)** | `57` prompt + **`160` gen tok** | Exact 4-step derivation (`7×3=21`, `4×5=20`, `21+20=41`, `50-41=9`, `"Final Answer: Maria receives 9 dollars in change"`) | `0` | `10` |
| **Zig code completion** | `38` prompt + `96` gen tok | Exact overflow-safe half-open binary search (`low + (high - low) / 2`) | `0` | `6` |

#### Matched Apple M5 Max Efficiency Comparison (Identical 236-Token Needle Prompt, `max_tokens=32`, Greedy)

| Runtime & Architecture | Active Layers / Resident Weights | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Global KV Scaling | Exact Needle Output |
|---|---:|---:|---:|---:|---|---|
| Native `qwen38-27b-official-hint8.rfrt` (`--mode vanilla --draft-mode none`) | 64L / `27.1 GiB` driver | `332.4` | `710.0` | `19.62` | `O(T)` across 16 full-attn layers | Exact (`COBALT-7491-QUARTZ`) |
| Native `qwen38-27b-official-hint8.rfrt` (`--mode vanilla --draft-mode cascade`) | 64L + speculative draft / `29.1 GiB` | `347.9` | `678.4` | `62.55` | `O(T)` across 16 full-attn layers | Exact (`COBALT-7491-QUARTZ`) |
| **Experimental `photon-hierarchical` `RecGen` (`full-dec1`, `C=[4,4]`, `K=16`)** | 80L (`64 dec1 + 12 enc2 + 4 dec2`, `4 enc1` freed = `2.62 GiB` saved) / `34.50 GiB` core | `1626.3` | `145.1` | `13.0` (`14.4` @ short prompt) | **Bounded:** `64.5 MiB` SWA ring + `O(T/16)` `enc[2]` KV (`3.05 MiB` alloc) + `128 MiB` recall scratch | Exact (`COBALT-7491-QUARTZ`) |

---

## 3. Code Deliverables & Reproducible Commands

### New & Extended Modules
- [`src/conversion/gdn_lift.zig`](../../../src/conversion/gdn_lift.zig): Exact left-multiplication Compact-WY GDN lifting, hierarchical binary-tree prefix scan, full GDN layer chunked execution with `conv1d` shift preservation, and closed-form coarse transition predictors (`.direct_ab`, `.compact_wy_factors`, `.state_action_ridge`).
- [`src/conversion/hier_attn.zig`](../../../src/conversion/hier_attn.zig): Exact disjoint chunked one-softmax attention, Helmert low-rank covariance summaries, unequal-size weighted child merges, Cauchy-Schwarz score bounds, 6-mode ablation harness, and explicit KV backing-store memory budget.
- [`src/conversion/analytical_wsp.zig`](../../../src/conversion/analytical_wsp.zig): Commutation error $\mathcal{E}_{\text{comm}}$, linear kernel-inclusion test, forward-only JVP local linearization, weighted prior-centered ridge with held-out $\lambda$ selection & automatic prior fallback, exact undo-weighted embedding SVD, stack output residual fitting, and closed-form RecGen top-chunker compilation.
- [`src/conversion/analytical_pipeline.zig`](../../../src/conversion/analytical_pipeline.zig): End-to-end streaming `--analytical-wsp` CLI runner (does not modify legacy `--wsp-init` behavior).
- [`src/photon/ops.zig`](../../../src/photon/ops.zig), [`src/photon/forward.zig`](../../../src/photon/forward.zig): `identity_bypass` lossless `[1,1]` parity route.
- [`src/conversion/init.zig`](../../../src/conversion/init.zig), [`src/conversion/wsp.zig`](../../../src/conversion/wsp.zig), [`src/conversion/metal_distill.zig`](../../../src/conversion/metal_distill.zig): Generalized `[C_1, C_2]` sweep overrides, exact `d_0_enc == D` embedding copy, `.recgen_l1_pair` activation collector, and `updateTopChunkerWeights`.
- [`tests/analytical_wsp_gates_test.zig`](../../../tests/analytical_wsp_gates_test.zig): 5-suite deterministic gate verification (`AWSP-G1` through `AWSP-G7`).

### Exact Rerun Commands

```sh
# 1. Run deterministic synthetic gate suite (G1–G7) + regression suites
zig build test -Dtest-filter=AWSP --summary all
zig build test -Dtest-filter=wsp --summary all
zig build test -Dtest-filter=HETERO --summary all

# 2. Run Qwen3.8-27B operator gates (G0 native BF16, G2 GDN WY + coarse fit, G3 one-softmax attn)
zig build convert -Doptimize=ReleaseFast -- --analytical-wsp \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2 \
  --run-gates operators --seq-len 128 --wsp-cal-tokens 512 --eval-windows 4 \
  --ledger-out docs/experiments/wsp/ledger.jsonl

# 3. Convert Qwen3.8-27B -> genuine PHOTON (C=[4,4], full-dec1, Dual Ridge conv[1], closed-form RecGen, HINT8-PC export)
zig build convert -Doptimize=ReleaseFast -- --analytical-wsp \
  --hf-dir zig-out/hf-cache/Qwen3.8-27B --corpus-dir zig-out/hf-cache/wikitext2 \
  --run-gates convert --layer-map full-dec1 --chunk-sizes 4,4 \
  --swa-window 128 --sparse-recall-k 16 --no-bos-sink-conv1 --compile-recgen \
  --seq-len 512 --wsp-cal-tokens 2048 --eval-windows 4 --gen-tokens 64 \
  --export-rfrt zig-out/models/exp-wsp-qwen38-27b-c44-fulldec1-nobos-recgen-hint8pc.rfrt \
  --ledger-out docs/experiments/wsp/ledger.jsonl

# 4. Run exported 27B PHOTON RecGen checkpoint on Metal 4
./zig-out/bin/refract generate \
  --model zig-out/models/exp-wsp-qwen38-27b-c44-fulldec1-nobos-recgen-hint8pc.rfrt \
  --tokenizer zig-out/hf-cache/Qwen3.8-27B/tokenizer.json \
  --mode recgen --release-lower-encoders --sparse-recall-k 16 --temp 0 --max-tokens 64 --stats \
  --prompt "The capital of France is"
```

---

## 4. Open Issues & Separate Fallback Hypotheses

1. **Short-context decode speed vs `dec[1]` depth (`full-dec1` vs `asymmetric`):** Strictly gradient-free conversion preserves capability (`+1.74%` PPL on 27B) only when all 64 token-rate layers stay in `dec[1]`. Pruning `dec[1]` (e.g. `44/64` for `1.45×` fewer token-rate FLOPs) collapsed PPL by `+1616.7%` without gradient adaptation. **Separate fallback hypothesis (not executed here per §2.6):** use our analytical WSP initialization as the starting point for lightweight gradient-based adaptation (LoRA/distillation) of pruned `dec[1]` + `enc[1..2]`/`dec[2]`, then compare quality-matched throughput.
2. **Metal kernel fusion for `photon-hierarchical` `MetalSession`:** `MetalSession` currently uses `61,049` dispatches across 236-token prefill + 32-token decode (`145.1 tok/s` prefill vs `710.0 tok/s` in `qwen38`'s fused W8A8 prefill path). Porting `qwen38`'s fused prefill/decode kernels and speculative decoding into `MetalSession` is a pure kernel-level optimization that would directly lift `photon-hierarchical` throughput without changing model weights.
3. **Full benchmark suite & multi-thousand-token long-context eval:** Current quantitative capability validation covers disjoint WikiText-2 (`T=128, 512`), 236-token needle retrieval past `W=128`, arithmetic reasoning, and code completion. Scaling `refract-convert --analytical-wsp` evaluation to `T=4096..32768`, full RULER, MMLU-Pro, GSM8K, and IFEval remains future work.
4. **Online one-softmax moment kernel in Metal `MetalSession`:** Currently `hier_attn.zig` proves one-softmax selective refinement on CPU against real 0.8B/27B activations (`1.28×–2.34×` lower error than `sparse_only`), while `MetalSession` uses Lightning Indexer 3-branch exact recall. Fusing coarse mean background into `MetalSession`'s 3-branch recall softmax is a direct next kernel step.

---

## 5. References

- **[R1]** Yuma Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, ACL 2026 (§§2.1–2.3, Appendices A–B). Normative architecture, causal masks, HierGen/RecGen derivation.
- **[R2]** Fujitsu press release (2026-12-04), *Fujitsu accelerates transformer-based LLMs up to 10x with new AI architecture and model conversion technology*. Vendor-reported Laguna S 2.1 / Inkling 2 Small conversion workload; proprietary conversion method undisclosed.
- **[R3]** Seishi Okamoto, Fujitsu Technology Update 2026 (2026-12-09), slide 6. Motivates investigating "Particle · read exactly" + "One softmax" hierarchical attention as an independent research hypothesis.
- **[R4]** Songlin Yang, Jan Kautz, Ali Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, arXiv:2412.06464. Recurrent/chunkwise forms and UT/Compact-WY representation.
- **[R5]** Bo Li et al., *WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming*, arXiv:2611.25476. Forward-only executable weight edits.
- **[R6]** Junru Hu et al., *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations*, arXiv:2611.09382. Gradient-free weight edits on Qwen3.5-0.8B/9B and reliability limits.
- **[R7]** Hyunjong Ok, Jaeho Lee, *Weight-Space Programming Doesn't Need Transformers*, arXiv:2611.22055.
- **[R8]** Michael Zhang et al., *LoLCATs: On Low-Rank Linearizing of Large Language Models*, arXiv:2410.10254. Operator-level evaluation principle (gradient training recipe not used).
- **[R9]** Refract repository (`CerebralCoding/refract`, base commit `45411d9185639475f4484611fa91a935e4c2c718`).
