# C1-PROTO: Concrete Experimental Design for Dense Transformer-to-PHOTON Conversion

**Task ID:** `C1-PROTO`  
**Track Status:** Independent Parallel Conversion Research (C1 Design Complete; Ready for C2 Offline Execution after `G1-MODELIO`)  
**Design Date:** 2026-12-08  
**Normative Dependencies:** [docs/PHOTON_SPEC.md](../docs/PHOTON_SPEC.md) (frozen at Gate G0, commit `495c805`), [research/CONVERSION.md](CONVERSION.md), [docs/MANDATE.md](../docs/MANDATE.md) (§2, §6, §10, §14)

> **STRICT ISOLATION & EPISTEMIC BOUNDARY**
> 1. **Zero Core Runtime Contamination:** All conversion training, distillation, and weight-export scripts for C2 run in an **isolated offline research harness** outside `build.zig`, `src/`, `kernels/`, and `tests/`. Offline research tooling (e.g., Python/PyTorch/MLX for gradient-based distillation) MUST NEVER become a build or runtime dependency of Refract's production Zig/Metal engine (Mandate §2).
> 2. **Independent Research Hypotheses Only:** Every mapping, initialization, and distillation schedule below is an **independent Refract experimental protocol** — NOT a claim to reproduce Fujitsu's unpublished Kozuchi PHOTON conversion method.
> 3. **Zero Core Schema Changes Required:** The primary C1/C2 conversion target (`SmolPHOTON-L2-U7` / `SmolPHOTON-L2-U8`) conforms 100% to the frozen `docs/PHOTON_SPEC.md` §3/§8 tensor contract and `G1-MODELIO`'s scalar-`n_layers` `RFRT` v1 checkpoint schema. No core G1–G7 interface changes are requested.

---

## 1. Exact Teacher-to-PHOTON Architecture & Layer Mapping

### 1.1 Frozen Teacher Baseline (`HuggingFaceTB/SmolLM2-135M`)

Verified directly from Hugging Face Hub `config.json` and API metadata on 2026-12-08 ([research/sources_conversion.md](sources_conversion.md)):

- **Repository & Pinned SHA:** `HuggingFaceTB/SmolLM2-135M` (`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`), paired instruct model `HuggingFaceTB/SmolLM2-135M-Instruct` (`12fd25f77366fa6b3b4b768ec3050bf629380bac`).
- **License:** **Apache-2.0** (ungated).
- **Architecture (`LlamaForCausalLM`):**
  - $V = 49,152$, $N = 30$ layers, $D = 576$, $d_{\text{ff}} = 1,536$ (SwiGLU, `silu`), `attention_bias = false`
  - GQA: $n_h = 9$, $n_{kv} = 3$, $d_h = 64$ (`n_h % n_kv == 0`, `d_h % 2 == 0` — exact match to `PHOTON_SPEC.md` §3.1)
  - `rms_norm_eps = 1e-5`, `rope_theta = 100000.0`, `max_position_embeddings = 8192`, `tie_word_embeddings = true`
  - **Exact per-layer parameters:** $2(576)(576) + 2(576)(192) + 3(576)(1536) + 2(576) = \mathbf{3,540,096}$.
  - **Exact teacher total parameters:** $30 \times 3,540,096 + 576\text{ (final norm)} + 49,152 \times 576\text{ (tied emb/head)} = \mathbf{134,515,008}$ (100% exact match to HF `safetensors.total`).

### 1.2 Target PHOTON Topologies & Exact Layer Allocation

To satisfy `docs/PHOTON_SPEC.md` §3.1–§3.5 & §8.1 cleanly:
- **Level-1 encoder token dim:** $D_0^{\text{enc}} = D / C_1 = 576 / 4 = \mathbf{144}$ (`chunker[1] = concat`, 0 params; explicitly exempt from head-divisibility per `PHOTON_SPEC.md` §3.2, while $D_1 = C_1 D_0^{\text{enc}} = 576$ satisfies $n_h d_h = 9 \times 64 = 576$).
- **Core hidden dim & decoder dim:** $D_1 = D_2 = D_0^{\text{dec}} = \mathbf{576}$, $d_{\text{ff}} = 1,536$, $n_h = 9$, $n_{kv} = 3$, $d_h = 64$.
- **Hierarchy & adapters:** $L = 2$, $C = [4, 4]$ (meta-context $B = C_{\le 2} = 16$), $R = [2, 2]$, `chunker[2] = rmsnorm_linear` ($4D^2 + 5D = \mathbf{1,329,984}$ params), `conv[1]` and `conv[2]` ($R_l = 2$, $2D^2 + 2D = \mathbf{664,704}$ params each), `start_latent_mode = learned` ($+576$ params), untied `enc_embed` (`[49152, 144]`), `dec_embed` (`[49152, 576]`), and `lm_head` (`[49152, 576]`).

Because `SmolLM2-135M` has $N = 30$ layers (not divisible by 4 stacks), C1 defines **two primary uniform-stack targets** (100% compatible with `G1-ORACLE` / `G1-MODELIO` scalar `n_layers` with zero schema changes), **one stepping-stone $L=1$ diagnostic**, and **one offline asymmetric ablation**:

| Target Config ID | $L$ | $C_1 \dots C_L$ ($B$) | $R_1 \dots R_L$ | Stack Layer Counts (`enc[1] / enc[2] / dec[2] / dec[1]`) | Teacher Layer Mapping (0-based `0..29`) | Total Params (Exact) | Delta vs. Teacher (`134,515,008`) | `RFRT` v1 Scalar `n_layers` Compatible? | Role |
|---|---:|---|---|---|---:|---:|---:|---|---|
| **`SmolPHOTON-L2-U7`** *(Primary Target)* | 2 | `[4, 4]` (16) | `[2, 2]` | `7 / 7 / 7 / 7` (28 layers) | `enc[1]`: `0..6`<br>`enc[2]`: `7..13`<br>`dec[2]`: `16..22`<br>`dec[1]`: `23..29`<br>*(drops middle `14..15`)* | **165,485,952** | **+30,970,944** (`+23.02%`) | **Yes (`n_layers=7`)** | Primary C2/C3 conversion & `RecGen` target; exports directly to Refract runtime |
| **`SmolPHOTON-L2-U8`** *(Zero-Drop Uniform)* | 2 | `[4, 4]` (16) | `[2, 2]` | `8 / 8 / 8 / 8` (32 layers) | `enc[1]`: `0..7`<br>`enc[2]`: `8..13` + 2 id-res<br>`dec[2]`: `14..21`<br>`dec[1]`: `22..29` | **179,646,336** | **+45,131,328** (`+33.55%`) | **Yes (`n_layers=8`)** | Zero-layer-drop control (2 identity-residual layers $W_o=0, W_{\text{down}}=0$ at top of `enc[2]`) |
| **`SmolPHOTON-L1-U15`** *(Stepping Stone)* | 1 | `[4]` (4) | `[2]` | `15 / — / — / 15` (30 layers) | `enc[1]`: `0..14`<br>`dec[1]`: `15..29` | **170,570,304** | **+36,055,296** (`+26.80%`) | **Yes (`n_layers=15`)** | Block-Transformer-like $L=1$ diagnostic (`HierGen` only; per SPEC §5.1, `RecGen` rejected on $L=1$ when $D_0^{\text{enc}} \neq D_0^{\text{dec}}$) |
| **`SmolPHOTON-L2-CH`** *(Offline Ablation)* | 2 | `[4, 4]` (16) | `[2, 2]` | `6 / 12 / 6 / 6` (30 layers) | `enc[1]`: `0..5`<br>`enc[2]`: `6..17`<br>`dec[2]`: `18..23`<br>`dec[1]`: `24..29` | **172,566,144** | **+38,051,136** (`+28.29%`) | Offline only (requires per-stack `n_layers` ADR only if proven superior) | Tests H1 (coarse-heavy allocation vs. uniform stacks) using all 30 teacher layers |

### 1.3 Exact Per-Module Parameter Breakdown & Delta Accounting (`SmolPHOTON-L2-U7`)

Every count below matches `docs/PHOTON_SPEC.md` §8.1 to the exact integer:

| Module | Tensor Shapes (`D=576, D_0_enc=144, d_ff=1536, V=49152`) | Exact Params | Origin / Delta vs. Teacher |
|---|---|---:|---|
| `enc_embed.weight` | `[49152, 144]` | `7,077,888` | **New** (`+7,077,888`) |
| `chunker[1]` (`concat`) | — | `0` | Parameter-free concat (`4 × 144 -> 576`) |
| `enc[1]` (7 layers + `final_norm`) | $7 \times 3,540,096 + 576$ | `24,781,248` | Cloned from teacher layers `0..6` + new stack norm |
| `chunker[2]` (`rmsnorm_linear`) | `norm:[2304]`, `proj.w:[576,2304]`, `proj.b:[576]` | `1,329,984` | **New** ($4D^2 + 5D$) |
| `enc[2]` (7 layers + `final_norm`) | $7 \times 3,540,096 + 576$ | `24,781,248` | Cloned from teacher layers `7..13` + new stack norm |
| `start_latent` ($X_0^{(2)}$, `learned`) | `[576]` | `576` | **New** (`+576`) |
| `conv[2]` ($R_2 = 2$) | `weight:[1152,576]`, `bias:[1152]` | `664,704` | **New** ($2D^2 + 2D$) |
| `dec[2]` (7 layers + `final_norm`) | $7 \times 3,540,096 + 576$ | `24,781,248` | Cloned from teacher layers `16..22` + new stack norm |
| `conv[1]` ($R_1 = 2$) | `weight:[1152,576]`, `bias:[1152]` | `664,704` | **New** ($2D^2 + 2D$) |
| `dec_embed.weight` | `[49152, 576]` | `28,311,552` | Cloned from teacher `embed_tokens` |
| `dec[1]` (7 layers + `final_norm`) | $7 \times 3,540,096 + 576$ | `24,781,248` | Cloned from teacher layers `23..29` + teacher `model.norm` |
| `lm_head.weight` (untied) | `[49152, 576]` | `28,311,552` | **Untied clone** of teacher `embed_tokens` (`+28,311,552`) |
| **Total (`SmolPHOTON-L2-U7`)** | — | **`165,485,952`** | **`+30,970,944` (`+23.02%`)** |

**Key structural accounting insights:**
1. **91.4% of the net parameter increase (`+28.31M` of `+30.97M`) comes solely from untying `lm_head` from `dec_embed`** per `PHOTON_SPEC.md` §3.2. Excluding untying (e.g., on `SmolPHOTON-L2-CH` with all 30 layers), pure hierarchical overhead (`enc_embed` + `chunker[2]` + `conv[1..2]` + norms/start) is only **`9,739,584` params (`+7.24%`)**.
2. **RecGen resident footprint shrinks below the teacher:** Once `encoder_lower_weights` (`enc_embed` `7,077,888` + `enc[1]` `24,781,248` = `31,859,136` params) are released post-prefill (`PHOTON_SPEC.md` §6.5), resident weights drop to **`133,626,816`** params — **fewer than the 134,515,008-param dense teacher**.
3. **Analytical KV-cache compression at $T = 8,192$ (BF16, 2 bytes/elem):**
   - Teacher `SmolLM2-135M`: $30 \times 2 \times 8192 \times 3 \times 64 \times 2 = \mathbf{188,743,680\text{ B}}$ (**180.00 MiB/session**).
   - `SmolPHOTON-L2-U7` (`HierGen`, $M_1=2048, M_2=512, W_1=W_2=5$): `KV^(1)` `11,010,048 B` + `KV^(2)` `2,752,512 B` + `local_kv[1..2]` `53,760 B` = **`13,816,320 B` (13.18 MiB/session -> 13.66× reduction)**.
   - `SmolPHOTON-L2-U7` (`RecGen`, `KV^(1)` freed): `KV^(2)` + `local_kv[1..2]` = **`2,806,272 B` (2.68 MiB/session -> 67.26× reduction)**.

---

## 2. Exact Initialization & Training Recipes for All 5 Mandatory Arms

All five arms use the **exact same tokenizer** (`SmolLM2-135M` BPE, $V=49,152$), **exact same validation splits**, and **fixed PRNG seeds** (`seed = 42` primary; `seed = 137` replication for final best config). All forward passes strictly obey `PHOTON_SPEC.md` Convention P (§2.3), Appendix A.1 masks (§2.4), and right-padding-only validity masks (§6.1).

### 2.1 Component-Level Initialization Recipe (Shared by Arms A, B, C)

1. **Backbone Transformer Stacks (`enc[1]`, `enc[2]`, `dec[2]`, `dec[1]`):**
   - Copy $W_q, W_k, W_v, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}, \gamma_{\text{attn}}, \gamma_{\text{ffn}}$ verbatim from the mapped teacher layers (§1.2).
   - **Per-stack `final_norm` ($\gamma_{\text{final}}$):**
     - `dec[1].final_norm` := cloned verbatim from teacher's final `model.norm.weight` (preserves exact scale entering `lm_head`).
     - `enc[1].final_norm`, `enc[2].final_norm`, `dec[2].final_norm` := initialized to $\mathbf{1}_D$ (unit RMSNorm; preserves natural residual-stream scale).
   - *(For `SmolPHOTON-L2-U8` only)*: The 2 extra layers appended at the top of `enc[2]` are initialized as **exact identity residual blocks** ($W_o = 0$, $W_{\text{down}} = 0$; $W_q, W_k, W_v, W_{\text{gate}}, W_{\text{up}}$ copied from teacher layer `13` scaled by $0.1$, $\gamma = \mathbf{1}_D$) so they pass features unaltered at step 0 while maintaining non-zero input gradients.
2. **Embeddings & Output Head (`enc_embed`, `dec_embed`, `lm_head`):**
   - `dec_embed.weight` := clone of teacher `embed_tokens.weight` (`[49152, 576]`).
   - `lm_head.weight` := untied clone of teacher `embed_tokens.weight` (`[49152, 576]`).
   - `enc_embed.weight` (`[49152, 144]`):
     - **Primary (SVD-Init):** Compute thin SVD of centered teacher embeddings $E_{\text{teacher}} = U \Sigma V^\top$; set `enc_embed.weight` $= U_{:, :144} \Sigma_{:144}$ scaled by a scalar $c$ so that $\text{RMS}(\text{concat}(e_1, e_2, e_3, e_4)) = \text{RMS}(E_{\text{teacher}})$ (matching input variance expected by teacher layer `0`).
     - **Ablation (Random-Init):** $\mathcal{N}(0, \sigma_E^2)$ where $\sigma_E = \text{std}(E_{\text{teacher}})$. Tests H2.
3. **Context Chunker `chunker[2]` (`rmsnorm_linear`, $C_2=4, D=576$):**
   - **Primary (Mean-Pool Linear Init, H2):**
     - `chunker[2].norm.weight` := $\mathbf{1}_{4D}$ (matches RMS scale of concatenated encoder states).
     - `chunker[2].proj.weight` (`[576, 2304]`) := $\frac{1}{4}\big[I_{576} \;\big|\; I_{576} \;\big|\; I_{576} \;\big|\; I_{576}\big] + \mathcal{N}(0, 0.005^2)$ (smoothly averages the 4 level-1 states into level 2 while preserving per-channel geometry expected by teacher layer `7`, with tiny symmetry-breaking noise).
     - `chunker[2].proj.bias` := $\mathbf{0}_{576}$.
   - **Ablation:** Standard Kaiming/Xavier random init (`std = 1 / sqrt(4 * D)`).
4. **Context Converters `conv[1]`, `conv[2]` ($R_l = 2$, `[1152, 576]` + bias `[1152]`):**
   - **Primary (Near-Identity Split Init, H2):**
     - Reshape view `[R_l=2, D=576, D=576]`: set `weight[0] = I_576`, `weight[1] = I_576 + E_orth` where `E_orth ~ N(0, 0.01^2)` (ensures the 2 prefix tokens enter `dec[2]` and `dec[1]` inside the teacher's natural hidden-state manifold while giving attention heads distinct prefix keys for position 0 vs. position 1).
     - `bias` := $\mathbf{0}_{1152}$.
   - **Ablation:** Xavier random init (`std = 1 / sqrt(D)`).
5. **Top-Level Start Latent `start_latent` ($X_0^{(2)} \in \mathbb{R}^{576}$):**
   - **NEVER zero** (per `PHOTON_SPEC.md` §3.5 — avoids RMSNorm backward NaN/Inf).
   - Initialize to the **empirical mean hidden state of teacher layer `13` over 256 calibration BOS tokens** (or $\mathcal{N}(0, 0.02^2)$ rescaled to match teacher layer-13 RMS).
6. **Positional Encoding (RoPE / YaRN) Ablation Matrix:**
   - **Local decoders $\mathcal{G}^{(1)}, \mathcal{G}^{(2)}$:** ALWAYS reset to local intra-chunk positions `pos = 0 .. R_l + C_l - 2` (`0..4`) with teacher `rope_theta = 100000.0`, NEVER YaRN-scaled (`PHOTON_SPEC.md` §3.1).
   - **Global encoders $\mathcal{F}^{(1)}, \mathcal{F}^{(2)}$ — test three policies in C2:**
     - **R0 (Native PHOTON Index):** Standard positions `0 .. M_l - 1` with `rope_theta = 100000.0`.
     - **R1 (Stride-Matched RoPE — Primary Hypothesis):** Feed position indices `pos * C_{\le l}` (i.e., `4*m` in `enc[1]`, `16*m` in `enc[2]`) — mathematically equivalent to preserving the teacher's pretrained phase rotation per token distance across compressed chunks without modifying `rope_theta`. *(Note: requires recording whether R1 outperforms R0 at 2048 & 8192 context; R0 is 100% native to `PHOTON_SPEC.md` §3.1, whereas if R1 wins decisively, an explicit manifest `enc_rope_stride_scale` ADR would be proposed only after C3 evidence.)*
     - **R2 (Encoder-Only YaRN):** Apply P1 Appendix C.4 YaRN scaling strictly to `enc[1]` / `enc[2]` for 2048 -> 8192 extrapolation testing.

### 2.2 Detailed Specification of All 5 Mandatory Arms

| Arm | Description | Trainable Parameters | Loss Function & Hyperparameters | Purpose / Expected Verdict |
|---|---|---|---|---|
| **Arm 0** | **Unmodified Teacher (`SmolLM2-135M`)** | None (eval only) | Standard causal LM forward (BF16/FP32) | Quality ceiling & unconverted Transformer reference |
| **Arm A** | **Zero-Training Initialized PHOTON** | None (0 gradient steps) | §2.1 init loaded directly into `SmolPHOTON-L2-U7` | **Anti-spoofing control:** Expected severe PPL jump / incoherent generation; proves mechanical reshaping is NOT conversion |
| **Arm B** | **Frozen-Backbone Adapter-Calibrated PHOTON** | **Only** `enc_embed`, `chunker[2]`, `conv[1..2]`, `start_latent`, and new stack `final_norm`s (`9,740,160` params = 5.9% of student; all 28 teacher layers + `dec_embed` + `lm_head` **frozen**) | $\mathcal{L}_{\text{B}} = 0.5\,\mathcal{L}_{\text{token}} + 0.5\,T_\tau^2\,\mathcal{L}_{\text{KL}}(p_{\text{teacher}}^{(\tau)} \| p_{\text{student}}^{(\tau)}) + \alpha\,\mathcal{L}_{\text{rec}}$ ($\tau=2.0$, $\alpha=0.25$); AdamW, peak LR `1e-3`, cosine decay, **50M tokens** | Measures non-destructive adapter-only ceiling (H2, H5) |
| **Arm C** | **Staged Distilled + Continued-Pretraining PHOTON** | **Stage 1 (10M tokens):** Same 9.74M adapters only (LR `1e-3`, 500-step warmup).<br>**Stage 2 (40M / 190M / 490M tokens):** **Unfreeze all 165.5M params** with differential LRs (`1e-3` adapters, `1e-4` pretrained stacks & embeddings/head; 10× ratio; AdamW $\beta=(0.9,0.95)$, weight decay `0.01`, grad clip `1.0`). | $\mathcal{L}_{\text{C}} = \lambda_{\text{CE}}\mathcal{L}_{\text{token}} + \lambda_{\text{KL}} T_\tau^2 \mathcal{L}_{\text{KL}} + \alpha \mathcal{L}_{\text{rec}}$<br>- **Main schedule:** $\lambda_{\text{CE}}=0.5, \lambda_{\text{KL}}=0.5, \tau=2.0$ (with final 10% cooldown at $\lambda_{\text{CE}}=1.0, \lambda_{\text{KL}}=0.0$ to remove temperature bias).<br>- **Mandatory $\alpha$ sweep:** $\alpha \in \{0.0, 0.1, 0.25, 0.4\}$ (at 50M-token budget, then best $\alpha$ scaled to 200M & 500M tokens).<br>- **Mandatory stop-gradient ablation (H4):** At $\alpha=0.25$ (50M tokens), run BOTH `rec_loss_stop_grad_target = false` (P1 default, joint gradient into $\hat{X}^{(1)}$ and $X^{(1)}$) AND `rec_loss_stop_grad_target = true` (detach $X^{(1)}$ so encoder cannot collapse toward trivial constant latents!). | Tests H1–H5 end-to-end across compute curve (50M / 200M / 500M tokens) and quantifies HierGen vs. RecGen trade-off |
| **Arm D** | **Random-Init From-Scratch PHOTON (Matched Compute)** | All `165,485,952` params of `SmolPHOTON-L2-U7` initialized randomly ($\mathcal{N}(0, 0.02^2)$, residual out-proj scaled by $1/\sqrt{2 N_{\text{stack}}}$) | Pure $\mathcal{L}_{\text{token}} + \alpha\mathcal{L}_{\text{rec}}$ (same best $\alpha$ as Arm C; AdamW peak LR `6e-4`, cosine decay) trained for the **EXACT SAME TOTAL FLOPs** as Arm C (see §3.1 FLOP-matching rule!) | Controls for raw compute: proves whether pretrained init genuinely transfers knowledge beyond scratch PHOTON |

> **Stop-Gradient Policy Detail (`PHOTON_SPEC.md` §7.1):**
> By default, `PHOTON_SPEC.md` §7.1 flows gradients jointly into both $\hat{X}^{(1)}$ and $X^{(1)}$ in $\mathcal{L}_{\text{rec}}$. During *conversion* (unlike from-scratch training), an unconstrained encoder $X^{(1)}$ under large $\alpha$ can rapidly drift away from its pretrained representations to minimize cosine distance trivially. Therefore C2 **mandates** an explicit `stop_grad(X^(1))` ablation (`rec_loss_stop_grad_target = true` vs. `false`) and logs encoder representation drift $\text{CosSim}(X^{(1)}_{\text{t}}, X^{(1)}_{\text{init}})$ alongside $\mathcal{L}_{\text{rec}}$.

---

## 3. Local Apple M5 Max (128 GiB) Offline Experiment Protocol

### 3.1 Rigorous Compute / FLOP-Matching Rule (Arm C vs. Arm D)

Distillation in Arm C incurs extra **teacher forward-pass FLOPs** ($2 N_{\text{teacher}} \approx 2 \times 134.5\text{M} \approx 0.269\text{ GFLOP/tok}$ per step in Stage 1 & Stage 2). To prevent unfair compute hiding:
- **Student forward+backward FLOPs/tok** (approximate standard $6 N_{\text{active}}$ scaling; note hierarchical compression makes `enc[1]` run at $1/4$ rate and `enc[2]`/`dec[2]` at $1/16$ rate, so exact per-token FLOPs are computed explicitly in the C2 FLOP calculator from matrix shapes and sequence lengths $T, M_1, M_2, W_1, W_2$!).
- **Strict matching rule:** For every Arm C checkpoint evaluated at token count $K_C$ with total measured FLOPs $F_{\text{total}}(C) = F_{\text{student}}(K_C) + F_{\text{teacher\_fwd}}(K_{C,\text{KL}})$, Arm D (scratch PHOTON, no teacher forward) is granted the **exact extra tokens** $K_D = F_{\text{total}}(C) / f_{\text{student\_per\_tok}}$ so that **$F_{\text{total}}(D) \equiv F_{\text{total}}(C)$** (within 1%), AND Arm D is also logged at equal token count $K_C$ for transparency. Both equal-token and equal-FLOP checkpoints are reported!

### 3.2 Token Budgets, Memory & Wall-Clock Estimates on Verified Apple M5 Max

Verified local hardware ([research/CONVERSION.md](CONVERSION.md) §5.3 & `docs/TENSOR_ABI.md`): **Apple M5 Max, 18 CPU cores, 40-core GPU (`MTLGPUFamilyApple10`), 128 GiB unified memory (`107.52 GiB` recommended max working set)**.

- **Sequence length & batching:**
  - Primary training context: $T = 2,048$ (exact multiple of $B = 16$: $M_1 = 512, M_2 = 128$).
  - Long-context validation & optional Stage 3 adaptation: $T = 8,192$ ($M_1 = 2048, M_2 = 512$).
  - Micro-batch `4` × grad-accum `8` = effective batch **32 sequences = 65,536 tokens/step**.
  - **Chunked/Top-K KL Distillation Optimization:** Full-vocab KL over `[4, 2048, 49152]` in FP32 uses `1.61 GB` per logits tensor; computing exact cross-entropy + KL over top-$k=1024$ teacher logits (plus tail-mass bucket) or chunking along sequence dim keeps peak unified memory **$\le 8\text{ GiB}$** for `SmolPHOTON-L2-U7` (teacher BF16 `0.27 GB` + student FP32 master weights/grads/AdamW `2.65 GB` + activations/logits `~3–5 GB`).

| C2 Experiment Phase | Runs Included | Tokens / Run | Steps (65.5K tok/step) | Est. Memory | Est. Wall-Clock on M5 Max (40-core GPU, ~15–25K tok/s est.*) |
|---|---|---:|---:|---:|---|
| **Phase C2-0 (Sanity & Overfit)** | Arm 0 eval, Arm A zero-init eval, 1-batch overfit check (verifies indexing, Convention P, $\mathcal{L}_{\text{rec}}$ drops `< 0.05`) | 0.5M | 8–100 | ~4 GB | < 5 min |
| **Phase C2-1 (Ablation Sweep)** | Arm B (frozen), Arm C $\alpha \in \{0.0, 0.1, 0.25, 0.4\}$, stop-grad ablation, init ablation (SVD/mean-pool vs random), RoPE R0 vs R1, L1-U15 stepping stone, Arm D matched-FLOP control (total ~9 runs) | 50M | 763 | ~6–8 GB | ~35–55 min/run (~6–8 hrs total) |
| **Phase C2-2 (Scale-Up Conversion)** | Best Arm C (`SmolPHOTON-L2-U7` + `L2-U8` zero-drop check) vs. Arm D matched-FLOP control | 200M -> 500M | 3,052 -> 7,629 | ~6–8 GB | ~2.5–4 hrs (200M) / ~6–10 hrs (500M) |
| **Phase C2-3 (Instruct Retention)** | Paired `SmolLM2-135M-Instruct` conversion (90% FineWeb-Edu + 10% Smol-Smoltalk mixed distillation vs. Base-convert + SFT) | 100M | 1,526 | ~6–8 GB | ~1.5–2 hrs |

*\*Throughput estimates are planning bounds only, NOT measured claims; actual measured tok/s and wall-clock time on M5 Max MUST be recorded in C2 raw logs.*

### 3.3 Open Permissive Dataset Provenance (Verified 2026-12-08)

All datasets below are ungated, publicly verifiable on Hugging Face Hub, and carry explicit open licenses (no copyrighted or restricted corpora):

| Dataset (HF Repo) | Pinned Commit SHA (2026-12-08) | Verified License | Split / Role in C2–C3 |
|---|---|---|---|
| `HuggingFaceFW/fineweb-edu` (`sample-10BT` subset) | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | **ODC-By** | Primary distillation & continued-pretraining stream (first 500M packed tokens; last 5M tokens strictly held out for in-domain validation PPL at $T \in \{512, 2048, 8192\}$) |
| `Salesforce/wikitext` (`wikitext-103-raw-v1` test/val) | `b08601e04326c79dfdd32d625aee71d232d685c3` | **CC-BY-SA-3.0 / GFDL** | Held-out standard language modeling perplexity benchmark (token-only NLL/PPL) |
| `HuggingFaceTB/smol-smoltalk` | `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc` | **Apache-2.0** | Instruction/chat distillation mixture (10% mix in C2-3) & held-out chat-format retention eval |
| `HuggingFaceH4/ultrachat_200k` (`test_sft`) | `8049631c405ae6576f93f445c6b8166f76f5505a` | **MIT** | Held-out multi-turn instruction loss & chat adherence evaluation |
| **Refract Synthetic Retrieval Probe Suite** *(deterministic generator, seeded)* | In-repo deterministic spec (C2 harness) | Project-native | Exact-copy, passkey/needle-in-a-haystack, and key-value recall probes at lengths $T \in \{512, 2048, 8192\}$ crossing chunk ($C_1=4$) and meta-context ($B=16$) boundaries |

---

## 4. Strict Pass/Fail Falsification Criteria & Negative-Result Reporting

### 4.1 Mandatory Metrics (Reported Separately — Never Conflated)

Every checkpoint in Arms 0, A, B, C, and D MUST report a machine-readable JSON artifact containing:
1. **Token-only Validation NLL & PPL** ($\exp(\mathcal{L}_{\text{token}})$, NEVER including $\alpha \mathcal{L}_{\text{rec}}$) on FineWeb-Edu held-out and WikiText-103 at $T \in \{512, 2048, 8192\}$.
2. **HierGen vs. RecGen Separation:**
   - Mean bottleneck recursive cosine distance $\bar{D}_{\text{rec}} = \mathbb{E}[1 - \cos(\hat{X}^{(1)}, X^{(1)})]$ on teacher-forced validation sequences.
   - Multi-chunk rollout drift over 16 generated meta-contexts ($256$ tokens) from 64 held-out prompts: per-step $\text{KL}(p_{\text{HierGen}} \| p_{\text{RecGen}})$, greedy token-agreement horizon (mean tokens before first divergence), and open-ended RecGen degeneration rate (4-gram repetition ratio).
3. **Global-Attention Loss Probes:** Exact-match accuracy on synthetic passkey/needle retrieval and 8-token identifier copy across distances $\{64, 512, 1536, 4096\}$ tokens.
4. **Zero-Shot & Instruction Retention:** Zero-shot accuracy on HellaSwag, ARC-Easy, and SciQ (matching P1 Tables 2 & 9) plus chat-template/instruction compliance on `SmolLM2-135M-Instruct` (`ultrachat_200k` held-out).
5. **Runtime Verification (C3, once Refract G4/G6 is ready):** Export converted `SmolPHOTON-L2-U7` to `RFRT` v1 checkpoint (`is_synthetic_fixture = false`), verify CPU-oracle vs. Metal numerical parity, verify `enc_decode_invocations[0] == 0` in RecGen, verify observable `encoder_lower_weights` Metal buffer release (`-31.86M` params), and report **single-request (`concurrency=1`)** vs. **concurrent (`concurrency=2,4,8,16`)** throughput and memory separately at matched BF16/FP16 precision.

### 4.2 Quantitative Pass / Falsification Thresholds

| Hypothesis / Gate | **PASS Criterion** (Supports Hypothesis) | **FALSIFIED / FAIL Criterion** (Refutes or Revises Hypothesis) |
|---|---|---|
| **Anti-Spoofing Sanity (Arm A)** | Arm A (zero-training init) exhibits $\Delta\text{NLL} > +1.0$ (or PPL $> 2.5\times$ teacher) -> confirms nontrivial conversion is required | If Arm A somehow matched teacher, audit immediately for accidental bypass/teacher-leak bug! |
| **Transfer Efficiency (H3: Arm C vs. Arm D)** | At **matched total FLOPs** (200M & 500M budgets), Arm C beats Arm D (scratch PHOTON) by **$\ge 0.15$ validation NLL** (or reaches Arm D's 500M NLL in $\le 25\%$ of Arm D's FLOPs) | **Falsified** if Arm C's advantage over matched-FLOP Arm D is $< 0.05$ NLL at 200M/500M tokens (indicates warm-starting dense layers does not meaningfully transfer into PHOTON) |
| **Absolute Quality Recovery (Arm C vs. Arm 0)** | Arm C (`HierGen`) achieves token-only validation PPL within **$\le 1.20\times$ of Arm 0** (teacher) at 2048 context AND retains $\ge 85\%$ of teacher zero-shot accuracy delta over random chance | **Partial/Fail** if Arm C remains $> 1.35\times$ teacher PPL after 500M tokens -> report exact gap and required compute extrapolation; do NOT claim successful conversion |
| **RecGen Viability (H4: $\alpha$ Sweep)** | Best $\alpha > 0$ achieves $\bar{D}_{\text{rec}} < 0.15$, reduces RecGen-vs-HierGen rollout KL by $\ge 50\%$ vs. $\alpha=0$, AND keeps RecGen 4-gram repetition within $+5\%$ of HierGen over 256-token rollouts with $\le +0.05$ HierGen NLL penalty | **Falsified** if all tested $\alpha$ values either collapse RecGen ($\bar{D}_{\text{rec}} > 0.25$ or repetitive gibberish within 4 meta-contexts) OR degrade HierGen NLL by $> 0.15$ |
| **Adapter & Partitioning Value (H1, H2, H5)** | SVD+mean-pool+near-identity init beats random adapter init at 50M tokens by $\ge 0.05$ NLL; Stage 1 freeze-then-unfreeze beats immediate full unfreeze on both PPL and `-Instruct` retention | **Falsified** if structured init or selective freezing shows zero gain over random init / immediate unfreezing -> simplify recipe accordingly |
| **Global-Attention Bottleneck Check** | Needle/copy recall at distance 1536 stays $\ge 70\%$ of Arm 0 teacher accuracy | If average PPL passes but needle/copy accuracy collapses ($< 30\%$ of teacher), **flag explicitly as a structural bottleneck failure** (confirming §1.4 global-attention-loss risk) |
| **Gate to Future MoE Track (H6)** | Only unlock MoE conversion research (C4+) if dense `SmolPHOTON-L2-U7` passes H3, Absolute Quality Recovery, and RecGen Viability | If dense conversion fails under C2/C3, **halt MoE conversion** under this recipe and publish negative result |

### 4.3 Mandatory Negative-Result Reporting Rule

Per [docs/MANDATE.md](../docs/MANDATE.md) §14 and [research/CONVERSION.md](CONVERSION.md) §6.3:
- **Every negative result MUST be preserved and reported verbatim** in `research/CONVERSION_RESULTS.md` (exact NLL/PPL, $\bar{D}_{\text{rec}}$, KL drift, copy-probe failures, and wall-clock/FLOP cost).
- **Zero moving goalposts:** Thresholds in §4.2 are frozen before C2 execution begins. If an ablation fails, record the failure as a scientific finding rather than hiding the run or weakening metrics.
- **Zero Fujitsu compatibility claims:** Exported `RFRT` v1 checkpoints carry explicit metadata `architecture = "photon-hierarchical"`, `conversion_origin = "refract-independent-c2"`, `teacher_repo = "HuggingFaceTB/SmolLM2-135M"`, `teacher_sha = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"`, and `is_synthetic_fixture = false`.

---

## 5. Offline-to-Runtime Isolation Contract

To uphold Mandate §2 (pure Zig + Metal production runtime; zero Python/PyTorch/MLX production dependencies):

1. **Directory & Build Isolation:**
   - C2 offline conversion code lives in an isolated offline research workspace (or explicitly excluded `research/offline_conversion/` directory never referenced by `build.zig`, `src/`, `kernels/`, or `tests/`).
   - `zig build`, `zig build test`, and `zig build run` MUST succeed with zero Python/PyTorch/MLX installed and zero network access.
2. **One-Way Artifact Boundary (`RFRT` v1):**
   - The **only** interface between C2 offline conversion and the Refract runtime is the strict versioned `RFRT` v1 binary checkpoint format validated by `G1-MODELIO` (`src/model/validate.zig`).
   - Refract's `CheckpointReader` validates exact PHOTON hierarchy metadata, tensor names, shapes, alignment, and SHA-256 checksums, rejecting any raw Hugging Face / GGUF / ordinary Transformer weights outright.
3. **Core Gate Independence:**
   - Gate G5 ("Learned model") uses native from-scratch PHOTON training; C2/C3 conversion checkpoints MUST NEVER substitute for native PHOTON correctness or learned-model validation gates.
