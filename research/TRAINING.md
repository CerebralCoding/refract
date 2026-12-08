# Gate G5: Pure-Zig Learned PHOTON Models, Matched Baselines & Consistency Analysis

- **Gate**: G5 (`G5-TRAIN`) — Learned model verification, matched baseline quality, consistency $\alpha$ sweep, and independent `RecGen` drift analysis (`docs/MANDATE.md` §§6, 10, 12; `docs/PHOTON_SPEC.md` §§7, 8).
- **Implementation**: 100% pure Zig 0.17.1 FP32 reverse-mode autograd, AdamW optimizer, matched Vanilla Transformer baseline, corpus driver, and RFRT v1 exporter (`src/training/**`; zero Python, PyTorch, JS, or shell scripts; zero V1–V4/Mote code).
- **Hardware / Toolchain**: Apple M5 Max (18 CPU cores, 128 GiB unified memory), macOS arm64, Zig `0.17.1`, base commit `63291a6`.

---

## 1. Analytical Gradient Verification & Overfit Sanity (Pre-Training Foundation)

Before training comparative models, reverse-mode backprop was verified against central finite differences ($\varepsilon = 10^{-3}$) across every trainable parameter group (`enc_embed`, `dec_embed`, `lm_head`, `start_latent`, `chunker`, `encoder`, `converter`, `decoder`, and Vanilla `token_embed`/layers/`final_norm`/`lm_head`), exercising MHA, GQA ($n_{kv} < n_h$), all chunker variants (`.concat`, `.rmsnorm_linear`, `.pos_linear`, `.linear`), $\alpha = 0.0$, $\alpha = 0.25$ joint gradient, and $\alpha = 0.25$ stop-gradient encoder target (`stop_grad_target = true`).

Command: `REFRACT_GRAD_STATS=1 zig build test --summary all` (unsandboxed, Apple M5 Max — **60/60 tests passed**).

| Test Suite | Checked Params | Max Abs Error | Notes |
|---|---:|---:|---|
| `G5-GRAD-PHOTON-ALPHA0` ($L=2$, GQA, `rmsnorm_linear`, $\alpha=0.0$) | 198 | `3.176e-4` | FM-03 verified: top encoder $\mathcal{F}^{(L)}$ grad L2 norm = **`3.546e-1`** ($> 0$ at $\alpha=0$) |
| `G5-GRAD-PHOTON-ALPHA025` (`rmsnorm_linear`, joint) | 198 | `3.578e-4` | Exact match to $\mathcal{L}_{\text{token}} + 0.25 \mathcal{L}_{\text{rec}}$ |
| `G5-GRAD-PHOTON-ALPHA025` (`pos_linear`, joint) | 198 | `3.548e-4` | Exact match across learned intra-chunk `pos_emb` |
| `G5-GRAD-PHOTON-ALPHA025` (`linear`, joint) | 191 | `2.815e-4` | Exact match across linear chunker |
| `G5-GRAD-PHOTON-ALPHA025` (`stop_grad_target = true`) | all tensors | `< 1e-3` | Verified against finite differences holding encoder target $X^{(1)}$ fixed |
| `G5-GRAD-VANILLA` (2-layer GQA Vanilla Transformer) | 81 | `2.160e-4` | Exact match across embeddings, RoPE/GQA, SwiGLU, RMSNorm, LM head |

*(Note: All 866 probed parameters agree within $\le 3.58 \times 10^{-4}$ absolute error, at the FP32 central-difference quantization floor $\approx \epsilon_{\text{f32}} |\mathcal{L}| / (2 \times 10^{-3})$.)*

**Mandate §10 Overfit Sanity (`G5-OVERFIT`)**:
- Tiny $L=2$ PHOTON ($C=[2,2], R=[2,2], D_0^{\text{enc}}=8, D=16, d_{\text{ff}}=32, N=1, V=259$) trained for 220 steps on the 44-byte passage `"The hierarchical encoder compresses blocks.\n"`.
- Initial step token NLL: **`5.5270`** $\to$ Final token NLL: **`0.00254`** (**PPL `1.0025`**, well below the `< 0.15` gate).
- Greedy `HierGen` from the 8-byte prefix `"The hier"` reproduces all **36/36 remaining bytes identically** (`exact_match = true`).

**RFRT v1 Learned Checkpoint Round-Trip (`G5-ROUNDTRIP-AND-DRIFT`)**:
- Trained $L=2$ models export with `is_synthetic_fixture = false` and real `provenance_seed`, pass strict `model.CheckpointReader` validation + SHA-256 verification, reload via `generation.loadWeightsFromReader`, and emit **bit-identical** FP32 `HierGen` pre-sample logits while `RecGen` executes with `enc_decode_invocations[0] == 0` and `fallback_to_hiergen_count == 0`.

---

## 2. Matched-Parameter Training Experiment Setup

All models use `model.ByteTokenizer` ($V = 259$: 256 raw bytes + PAD/BOS/EOS), untied embeddings and LM head, pre-norm RMSNorm ($\epsilon = 10^{-5}$), half-split RoPE ($\theta = 10000.0$), SwiGLU FFN, $D = 48$, $n_h = n_{kv} = 4$, $d_h = 12$, and **4 total Transformer layers** matched within **0.36%** total parameters:

| Model | Topology | Layers / Stack | $D_0^{\text{enc}}$ / $D$ / $d_{\text{ff}}$ | Exact Params | $\alpha$ | `stop_grad_target` |
|---|---|---:|---|---:|---:|---|
| `vanilla_transformer` | Flat causal Transformer | 4 | — / 48 / 132 | **138,192** | — | — |
| `photon_L1_C2` | $L=1$, $C=[2]$, $R=[2]$ (Block Transformer eq.) | 2 (×2 stacks) | 24 / 48 / 112 | **137,688** | `0.00` | — |
| `photon_L2_C2x2_alpha0.00` | $L=2$, $C=[2,2]$ ($B=4$), $R=[2,2]$ | 1 (×4 stacks) | 24 / 48 / 96 | **138,024** | `0.00` | `false` |
| `photon_L2_C2x2_alpha0.25_sg` | $L=2$, $C=[2,2]$ ($B=4$), $R=[2,2]$ | 1 (×4 stacks) | 24 / 48 / 96 | **138,024** | `0.25` | `true` |
| `photon_L2_C2x2_alpha0.25_joint` *(ablation)* | $L=2$, $C=[2,2]$ ($B=4$), $R=[2,2]$ | 1 (×4 stacks) | 24 / 48 / 96 | **138,024** | `0.25` | `false` |

- **Corpus (`src/training/corpus.zig`)**: Original self-contained English technical & narrative prose, strictly split into **8,800 train bytes** (137 non-overlapping 64-byte eval windows) and **1,635 strictly held-out validation bytes** (50 strided 64-byte eval windows, zero duplicated sentences).
- **Optimization**: Decoupled AdamW ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$, weight decay `0.01` on 2D weights only, global L2 gradient clip `1.0`), `lr = 5e-3` with 70-step linear warmup + cosine decay to `min_lr = 2e-4`, `steps = 900`, `batch_size = 8`, `seq_len = 64` (**453,600 next-token targets per model**), deterministic base seed `202605`.
- **Exact Command Executed**:
  ```sh
  zig build train -Doptimize=ReleaseFast
  ```
  *(Optional checkpoint file emission verified with `zig build train -Doptimize=ReleaseFast -- --out zig-out/train-artifacts --steps 5`; no large `.rfrt` binaries are committed to Git.)*

---

## 3. Token-Only Quality Metrics & Verified Learned Checkpoints

Per `PHOTON_SPEC.md` §7.1, **all perplexity values are strictly token-only** ($\text{PPL} = \exp(\mathcal{L}_{\text{token}})$), evaluated via the canonical G1 reference `photon.loss.computeLoss` (and apples-to-apples identical targets $t_{1:T-1}$ in `baseline.vanillaEvalLoss`), never contaminated by $\alpha \mathcal{L}_{\text{rec}}$.

| Model | Params | Train NLL | Train PPL | Held-Out Val NLL | Held-Out Val PPL | Val $\mathcal{L}_{\text{rec}}$ | Wall Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vanilla_transformer` | 138,192 | 0.5795 | 1.785 | 1.7959 | 6.025 | 0.0000 | 15.58 |
| `photon_L1_C2` | 137,688 | 1.4086 | 4.090 | 1.6363 | **5.136** | 0.0000 | 11.08 |
| `photon_L2_C2x2_alpha0.00` | 138,024 | 1.6205 | 5.056 | 1.7453 | **5.728** | 1.0505 | 8.13 |
| `photon_L2_C2x2_alpha0.25_sg` | 138,024 | 1.7318 | 5.651 | 1.8015 | 6.059 | 0.6711 | 8.19 |
| `photon_L2_C2x2_alpha0.25_joint` | 138,024 | 1.9005 | 6.689 | 1.9229 | 6.841 | 0.0314 | 7.98 |

**Key Observations**:
1. **Training Compute Efficiency**: At matched parameter count (~138K) and identical token budget (453.6K targets), $L=2$ PHOTON trains **1.92× faster** (`8.13s` vs `15.58s`) and $L=1$ PHOTON trains **1.41× faster** (`11.08s` vs `15.58s`) than the matched Vanilla Transformer on Apple M5 Max CPU due to reduced attention sequence length ($T/2$ and $T/4$).
2. **Held-Out Generalization**: Both `photon_L1_C2` (Val PPL **5.136**) and `photon_L2_C2x2_alpha0.00` (Val PPL **5.728**) outperform the matched Vanilla Transformer (Val PPL **6.025**, which overfits the small 8.8 KB train split more aggressively to Train PPL `1.785`).
3. **Stop-Gradient vs Joint $\mathcal{L}_{\text{rec}}$ Tradeoff**: At $\alpha = 0.25$, `stop_grad_target = true` reduces validation $\mathcal{L}_{\text{rec}}$ from `1.0505` to `0.6711` while keeping Val PPL near Vanilla (`6.059` vs `6.025`). In contrast, `stop_grad_target = false` drives $\mathcal{L}_{\text{rec}}$ down to `0.0314` by partially collapsing encoder bottleneck diversity, costing +0.78 Val PPL (`6.841`).

**Verified Learned `RFRT` v1 Checkpoints (`is_synthetic_fixture = false`, validated via `CheckpointReader`)**:
- `photon_l1.rfrt`: `554,144` bytes, `137,688` params, SHA-256 `7216243515f0809865f71ff7ea403f3316f0dee2329c68f126ab8ea2c72fc19a`
- `photon_l2_alpha0.rfrt`: `556,000` bytes, `138,024` params, SHA-256 `870bd44439e74e53038fbc114a302b9f5d3e2a9eb3b3efc53a18cd9d68609a9f`
- `photon_l2_alpha025.rfrt` (`sg=true`): `556,000` bytes, `138,024` params, SHA-256 `c6951f75bd224e4359190ba1a9f7c1fc48797ab62e6dbc844f2d8023ec8a43d8`

---

## 4. Independent `HierGen` vs `RecGen` Drift Evaluation

Evaluated independently using `generation.measureRolloutDrift` over 3 domain prompts × 64 greedy tokens (192 decode steps per comparison), comparing both Eager Teacher-Forced `HierGen` (`.hier_gen`) and Formal Meta-Context `HierGen` (`.hier_gen_meta`) against encoder-free `RecGen` (`.rec_gen`):

| Comparison | Mean Bottleneck Cos Dist | Mean KL (nats) | Max KL (nats) | Max Logit Abs Diff | Token Agreement | First Div Step |
|---|---:|---:|---:|---:|---:|---:|
| `L2 alpha=0.00` (`.hier_gen` vs `.rec_gen`) | `1.01097` | `4.3033` | `10.7027` | `10.9528` | `5.73%` | `2` |
| `L2 alpha=0.25 sg` (`.hier_gen` vs `.rec_gen`) | **`0.14822`** | **`2.7451`** | `9.2099` | `10.0949` | **`10.94%`** | `2` |
| `L2 alpha=0.25 joint` (`.hier_gen` vs `.rec_gen`) | `0.01688` | `1.8708` | `6.4684` | `11.5550` | `4.69%` | `2` |
| `L2 alpha=0.00` (`.hier_gen_meta` vs `.rec_gen`) | `0.96107` | `3.8334` | `10.1637` | `11.2411` | `20.31%` | `2` |
| `L2 alpha=0.25 sg` (`.hier_gen_meta` vs `.rec_gen`) | **`0.11834`** | **`2.6880`** | `6.5200` | `9.6720` | `11.46%` | `2` |
| `L2 alpha=0.25 joint` (`.hier_gen_meta` vs `.rec_gen`) | `0.01818` | `1.8071` | `7.6963` | `9.6711` | `22.40%` | `2` |

**Drift Takeaways**:
- Adding $\alpha = 0.25$ (`stop_grad_target = true`) cuts live rollout bottleneck cosine distance by **6.8×** (`1.011 -> 0.148`), reduces mean logit KL divergence by **36.2%** (`4.303 -> 2.745` nats), and nearly doubles eager-`HierGen` vs `RecGen` token agreement (`5.73% -> 10.94%`).
- Every $L=2$ comparison matches identically on tokens `0` and `1` and first diverges at exact step **`2 = C_1`**, directly matching `PHOTON_SPEC.md` §5.2–§5.4 (the exact step where `HierGen` feeds freshly re-encoded $X^{(1)}$ into $\mathcal{G}^{(2)}$ while `RecGen` feeds hat-fed $\hat{X}^{(1)}$).

---

## 5. Verbatim Generated Completions

All samples below are copied verbatim from `zig build train -Doptimize=ReleaseFast` (64 newly emitted bytes per prompt).

### 5.1 Greedy Decoding

**Prompt 1**: `"The coastal observatory records "`
- `Vanilla`              : `of total drift and tokens of extremetent states frot arept lofin`
- `PHOTON L1 (HierGen)`  : `the station the station the station the station the stattentice `
- `PHOTON L2 a0 HierGen` : `and the the the the the the the the the the the the the the the `
- `PHOTON L2 a0 RecGen`  : `ananararanoyoratra t t t t t tn n rar osr osr osn n n n n n n n `
- `PHOTON L2 a25 HierGen`: `the the the the state the state the stater the the station the s`
- `PHOTON L2 a25 RecGen` : `thcoselelelelelelelelelelelelelelelelelelelelelelelelelelelelele`

**Prompt 2**: `"A hierarchical encoder compresses "`
- `Vanilla`              : `the coal narres how the harbour station char the thidp.\nThidise `
- `PHOTON L1 (HierGen)`  : `and the store store station the station the statent the station `
- `PHOTON L2 a0 HierGen` : `the the the the the the the the the the the the the the the the `
- `PHOTON L2 a0 RecGen`  : `ththlorerererererererererererererererererererererererererererere`
- `PHOTON L2 a25 HierGen`: `and the the state the the the to content the the the the station`
- `PHOTON L2 a25 RecGen` : `anstthlelelelelelelelelelelelelelelelelelelelelelelelelelelelele`

**Prompt 3**: `"At dawn the harbour station "`
- `Vanilla`              : `checks the optical beacon, the tide the tide the the tes incaure`
- `PHOTON L1 (HierGen)`  : `the station store station station the station the station the st`
- `PHOTON L2 a0 HierGen` : `the the the the the the the the the the the the the the the the `
- `PHOTON L2 a0 RecGen`  : `ththloreasrerererererererererererererererererererererererererere`
- `PHOTON L2 a25 HierGen`: `trate the state the state the stater the the the state ther the `
- `PHOTON L2 a25 RecGen` : `trcoselelelelelelelelelelelelelelelelelelelelelelelelelelelelele`

### 5.2 Seeded Stochastic Sampling (`temp = 0.70, top_k = 12, top_p = 0.95, seed = 203382`)

**Prompt 1**: `"The coastal observatory records "`
- `Vanilla`              : `of gorthern chermbock head of baseline redger everl finoatinensi`
- `PHOTON L1 (HierGen)`  : `the presse local basides calm ferited record froupers att preces`
- `PHOTON L2 a0 HierGen` : `and compring agaty bair dier acous wone stones ristes titer fore`
- `PHOTON L2 a0 RecGen`  : `anatrearreoyorenacan ms s s rarsn ndr r r n r ose n  bn n  tr n `
- `PHOTON L2 a25 HierGen`: `the complation, seant.\nThen dign and seases atar, and tide, leve`
- `PHOTON L2 a25 RecGen` : `thclthlelaleleralililaleleararanlelaleleleaclilethlesulaliraerle`

**Prompt 2**: `"A hierarchical encoder compresses "`
- `Vanilla`              : `each daith farsits to matter from sustal encoded derefinenorarch`
- `PHOTON L1 (HierGen)`  : `instricks over fusts and conceast beconstructs botting bawe summ`
- `PHOTON L2 a0 HierGen` : `incompaw furings the the the comprical stop clear froction.\nThe `
- `PHOTON L2 a0 RecGen`  : `inprmeroreasamrearreairererererereairerereairerereatreapreesrere`
- `PHOTON L2 a25 HierGen`: `prain tation regocks the the compress and bendant war docate pas`
- `PHOTON L2 a25 RecGen` : `prrechlalileleliatleatlelelileleleatleleliatlileleatleanlainlile`

**Prompt 3**: `"At dawn the harbour station "`
- `Vanilla`              : `construment levels boundation and staity headllineditor arate sh`
- `PHOTON L1 (HierGen)`  : `tion the shing contative verifighling lames the statures a compr`
- `PHOTON L2 a0 HierGen` : `trand stor prons and plows comprery remaily the the depieration `
- `PHOTON L2 a0 RecGen`  : `trleouloomedreatrerereatriacrereavatatacacrerererereesacrerereas`
- `PHOTON L2 a25 HierGen`: `tive the siew pres barated coart dow tigh states the reare seand`
- `PHOTON L2 a25 RecGen` : `tipaseleleailelelelileinlaleleliliatlentarlelelilelencarleleatar`

---

## 6. Honest Limitations & Scope Boundary

1. **Tiny Local Demonstration Scale**: These ~138K-parameter byte-level models trained for 900 steps (~454K tokens on an ~8.8 KB original corpus in ~60s on a single Apple M5 Max CPU) validate end-to-end learnability, gradient correctness, checkpoint serialization, and comparative hierarchy dynamics. They are **not** Pile-scale 600M/1.2B pretraining runs (P1 Appendix D.1 uses 134B tokens on DGX H200).
2. **Residual `RecGen` Drift at Tiny Scale**: Although $\alpha = 0.25$ (`stop_grad_target = true`) substantially reduces bottleneck cosine distance (`1.011 -> 0.148`) and logit KL (`4.30 -> 2.75` nats), 138K byte-level `RecGen` rollouts still drift into period-2 (`C_1 = 2`) character loops after the initial chunk while `HierGen` emits valid domain words (`the station`, `the state`, `compress`, `tide`). This directly illustrates P1 Appendix C.3's caveat that teacher-forced `HierGen` perplexity does not imply zero-drift `RecGen` at low capacity or incomplete bottleneck consistency.
3. **Byte-Level vs Subword Tokenization**: `ByteTokenizer` ($V=259$) keeps the pipeline self-contained and deterministic, but forces a 2-level hierarchy ($B = 4$ bytes) to compress roughly one short word per meta-context rather than 16 subword tokens as in P1's $V=32000, C=(4,4)$ models.
