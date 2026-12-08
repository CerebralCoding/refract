# Transformer-to-PHOTON Conversion Research (Track C0)

**Task ID:** `C0-CONV`  
**Track Status:** Independent Parallel Research Track (C0 Complete; C1–C3 Planned)  
**Research Snapshot Date:** 2026-12-08  
**Governance:** [docs/MANDATE.md](../docs/MANDATE.md) (§3, §10, §14) and [docs/PLAN.md](../docs/PLAN.md)

> **STRICT ISOLATION & EPISTEMIC BOUNDARY**
> 1. **Zero Core Contamination:** Track C0–C3 is strictly isolated from core Refract gates (G0–G7). Nothing in this document modifies, extends, or constrains the native PHOTON mathematical specification (`docs/PHOTON_SPEC.md`) or runtime baseline.
> 2. **Vendor Claims vs. Hypotheses:** Fujitsu's December 4, 2026 announcement (P4) is treated strictly as **vendor-reported, unverified performance claims**, never as an implementation specification. All conversion mechanisms proposed for C1–C3 are **Refract research hypotheses**, NOT reconstructions of Fujitsu's unpublished conversion technology.
> 3. **Clean-Room & Provenance Compliance:** Unofficial conversion implementation `V3` (`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`) and unofficial artifact `V4` (`Kiyo1130/Inkling2-mini-unlock-PHOTON`) were **not** inspected, cloned, or incorporated. No third-party weights or code were imported.

---

## 1. Exact Audit of P4 (Fujitsu Kozuchi PHOTON, 2026-12-04)

### 1.1 Access & Verification Status of P4

Direct automated HTTP retrieval of P4 (`https://global.fujitsu/en-global/pr/news/2026/12/04-02`), its Japanese counterpart (`https://global.fujitsu/ja-jp/pr/news/2026/12/04-02`), and P3 (`https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture`) returned a **Vercel Security Checkpoint** anti-bot challenge on 2026-12-08. Per Refract operational policy, the anti-bot gate was **not** bypassed. Figures and footnotes below are audited by cross-referencing the standing Mandate seed ([docs/MANDATE.md](../docs/MANDATE.md) §14), public search-indexed press release extracts, Japanese/English press coverage from 2026-12-04 (PR Times, Impress, ITmedia/BigGo/CryptoBriefing), and direct inspection of the **base open-weight models' official Hugging Face `config.json` files**.

### 1.2 Audit of Vendor-Reported Models and Claims (Unverified)

Every performance figure below is **VENDOR-REPORTED / UNVERIFIED** and has **not** been independently reproduced by Refract.

| Subject in P4 | Claim Type | Vendor-Reported Claim (Unverified) | Public Base Model Verification (HF `config.json`, 2026-12-08) | Key Missing Disclosures in P4 |
|---|---|---|---|---|
| **Laguna S 2.1 (converted)** | Converted open-weight Transformer -> PHOTON | **11.4×** inference throughput vs. unconverted baseline; described as preserving accuracy under ~1M-token long-context workloads | `poolside/Laguna-S-2.1` (SHA `0f573140...`): **117.56B** total params (`safetensors.total: 117,561,977,600`), ~8B active MoE (256 routed experts, `num_experts_per_tok=10`), 48 layers (**36 `sliding_attention` [window 512] + 12 `full_attention`**), `hidden_size=3072`, 48 Q / 8 KV heads, `max_position_embeddings=1,048,576`, hybrid YaRN RoPE (`factor=128.0`) on full attn, license `OpenMDW-1.1` | Exact conversion algorithm, training/calibration token budget, converted checkpoint tensor schema, per-benchmark accuracy delta before/after conversion, single-request latency (TTFT/ITL), concurrency batch size, quantization precision (FP8/NVFP4/BF16), HierGen vs. RecGen mode |
| **Inkling 2 Small (converted)** | Converted open-weight Transformer -> PHOTON | **9.3×** inference throughput vs. unconverted baseline under ~1M-token long-context workloads | `thinkingmachines/Inkling-2-Small` (SHA `885d78bf...`): **594.05B** total params (`safetensors.total: 594,050,672,720`), ~17B active multimodal MoE (`n_routed_experts=384`, `n_shared_experts=0`, `num_experts_per_tok=8`), 48 text layers (**40 local sliding-window layers [window 1024] + 8 global layers**), `hidden_size=4608`, 48 Q / 8 KV heads, `model_max_length=1,048,576`, license `Apache-2.0` | Same as above, plus whether vision/multimodal tower was preserved or text-only evaluated, and how mixed NVFP4/MXFP8 native weights interacted with conversion |
| **Fujitsu Kozuchi PHOTON 35B A3B (native)** | From-scratch native PHOTON model | **Up to 8.3×** throughput vs. baseline; **56.5%** geometric mean across 26 benchmarks vs. **37.6%** for Gemma 4 26B A4B (winning **21 of 26** benchmarks) | No public Hugging Face repo, `config.json`, tensor specification, or weights found (see §2). Baseline verified: `google/gemma-4-26B-A4B` (SHA `24548b62...`): **25.81B** total params (`safetensors.total: 25,805,936,206`), 30 text layers, `hidden_size=2816`, 128 experts (`top_k_experts=8`), `sliding_window=1024`, `max_position_embeddings=262,144`, license `Apache-2.0` | Full list of 26 benchmarks & per-task scores, prompt templates/shot counts, total training tokens & corpus, exact PHOTON hierarchy ($L$, $C_l$, $R_l$, MoE placement inside encoder vs. decoder), whether RecGen or HierGen was benchmarked, exact quantization/serving engine |
| **Hardware footprint headline** | Extrapolated deployment claim | "1 GPU server instead of ~10 GPU servers" for long-context workloads | N/A (marketing extrapolation from the 9.3×–11.4× throughput figures above) | Assumes workload matches the specific 4× B300 / 15:1 / 90% KV-hit / concurrent benchmark envelope; does not generalize to interactive concurrency=1 decoding or cold-cache workloads |

### 1.3 Audit of P4 Footnotes & Benchmark Conditions (Vendor-Reported, Unverified)

The P4 footnotes and methodology notes constrain the headline 9.3×–11.4× speedup claims to a very specific serving envelope:

1. **Hardware:** Single **Fujitsu PRIMERGY GX2580 M8s** node using **4 of 8 NVIDIA B300 GPUs** (massive HBM bandwidth and capacity far exceeding single-client or Apple Silicon unified-memory regimes).
2. **Execution Regime:** **Concurrent multi-request execution** (aggregate serving throughput across many simultaneous requests), **NOT** single-request interactive token rate (`concurrency = 1`).
3. **Workload Shape:** Long-context agentic/document processing (~1M token context scale) with a **15:1 input-to-output token ratio** (heavily prefill/context-dominated rather than decode-dominated).
4. **Prefix / KV Cache Regime:** **90% KV cache hit rate** — meaning 90% of prompt prefixes are already resident/reused across requests. Under a 90% prefix hit rate and 15:1 I/O ratio, effective prefill compute is heavily amortized and serving throughput is overwhelmingly dominated by **KV-cache memory residency and read bandwidth per concurrent session**, precisely where hierarchical latent compression amplifies maximum batch size (concurrency) and therefore aggregate throughput.
5. **Quality Comparison (Native 35B A3B vs. Gemma 4 26B A4B):** **26-benchmark geometric mean** (56.5% vs. 37.6%, winning 21/26). Note that:
   - Total parameter budgets are **unmatched** (35B total vs. 25.8B total; active parameter counts 3B vs. ~3.8–4B are closer but still differ in architecture and training data).
   - No matched-baseline quality scores are disclosed in the public summary for the **converted** Laguna S 2.1 or Inkling 2 Small checkpoints (only a qualitative claim of accuracy preservation).

### 1.4 Critical Architectural Observation from Base Model Configs (Refract Observation, NOT Fujitsu Method)

Direct inspection of `poolside/Laguna-S-2.1/config.json` and `thinkingmachines/Inkling-2-Small/config.json` reveals an important structural fact that must inform Refract's conversion research:

- **Both** converted models reported in P4 are **already hybrid local/global MoE Transformers**:
  - `Laguna-S-2.1`: **36 of 48 layers (75%)** use bounded `sliding_attention` (window 512); only **12 layers (25%)** use `full_attention`.
  - `Inkling-2-Small`: **40 of 48 layers (83.3%)** are local sliding-window layers (window 1024); only **8 layers (16.7%)** are global layers.
- **Implication for Refract C1–C3:** Converting a **purely global-attention dense Transformer** (like LLaMA, SmolLM2, or Qwen3, where 100% of layers attend globally across the full sequence) imposes a **strictly harder global-attention-loss problem** than converting a model where 75–83% of layers already operate on bounded local windows. Conversely, converting dense models avoids MoE router instability during initial conversion validation.

### 1.5 Audit of Primary Papers P1 & P2 for Conversion Content

Direct inspection of P1 (`https://aclanthology.org/2026.acl-long.1778.pdf`, ACL 2026 Long Papers pp. 38365–38383), P1's Responsible NLP Checklist (`2026.acl-long.1778.checklist.pdf`), and P2 (`https://arxiv.org/html/2512.20687v2`) confirms:

- **Zero conversion method is described in P1 or P2.** Every PHOTON model in P1 (600M, 900M, 1.2B LLaMA-style models on 134B tokens of Pile-uncopyrighted; and Appendix C.6's 2.4B Qwen3-style model on 664B tokens of RefinedWeb at context 4096) was **pre-trained from scratch**.
- **Clarification on P1 Appendix C.6 ("Qwen3-based PHOTON", p. 38380):** The phrase "Qwen3-based PHOTON" refers to using Qwen3-style Transformer blocks as the architectural backbone trained from scratch on RefinedWeb (664B tokens), **not** converting a pretrained Qwen3 checkpoint.
- **Relevant Positional-Encoding Finding in P1 Appendix C.4 (Table 7, p. 38379):** P1 applies zero-shot YaRN context-window extrapolation (2048 -> 4096 -> 8192) **only to the encoder-side context encoders**, leaving local decoders untouched because local decoder sequence lengths ($R_l + C_l$) are invariant to global context length. Next-token loss improves (1.978 -> 1.933 -> 1.862) while recursive cosine loss remains bounded (0.133 -> 0.145 -> 0.147). This directly informs Hypothesis H-RoPE in §4.
- **No official code or checkpoints** are linked in P1, P1's ACL checklist, P2, or Yuma Ichikawa's publication/software pages.

---

## 2. Comprehensive Search Log (Papers, Patents, Repositories, Checkpoints)

All searches were executed on **2026-12-08**. Full URLs, endpoints, HTTP statuses, and artifact SHA-256 hashes are recorded in [research/sources_conversion.md](sources_conversion.md).

### 2.1 Summary of Search Results

| Category | Targets / Databases Searched | Exact Queries / Endpoints | Outcome (2026-12-08) | Interpretation |
|---|---|---|---|---|
| **Primary Papers & Venues** | ACL Anthology (`2026.acl-long.1778`), ACL Checklist, arXiv (`2512.20687v2`, web search `site:arxiv.org`) | Direct PDF/HTML fetch; `site:arxiv.org ("Yuma Ichikawa" OR "Naoya Takagi" OR "Takumi Nakagawa" OR "Yuzi Kanazawa" OR "Akira Sakai") "PHOTON" OR "hierarchical autoregressive"`; `export.arxiv.org` API query (`all:PHOTON+AND+all:Fujitsu`) | Only P1/P2 (`arXiv:2512.20687` / ACL 2026) located. Zero follow-up paper on Transformer-to-PHOTON conversion or PHOTON 35B A3B found. Note: `export.arxiv.org` API returned HTTP 503 (transient service error). | **Absence of evidence** in public preprints/ACL; a technical report may be unpublished, under review, or commercial-only. |
| **Patents (Global / US / JP / WIPO)** | Google Patents, WIPO PATENTSCOPE, USPTO, JPO / Japanese patent search | `site:patents.google.com "Fujitsu" ("PHOTON" OR "hierarchical autoregressive" OR "Yuma Ichikawa" OR "Naoya Takagi")`; `site:patentscope.wipo.int "Fujitsu" ("PHOTON" OR "hierarchical autoregressive" OR "Ichikawa")`; `"patents.google.com" "Fujitsu" "hierarchical" "autoregressive" OR "KV cache" "chunk" 2025 OR 2026`; `("富士通" AND ("PHOTON" OR "階層型自己回帰" OR "階層的自己回帰") AND ("特許" OR "公開特許" OR "特開" OR "WO2025" OR "WO2026"))` | **Negative result:** 0 published Fujitsu patents/applications located matching PHOTON or Transformer-to-PHOTON conversion. (One complex boolean Google Patents query returned empty web-search summary.) | **NOT proof of no patent filings.** Under JPO/PCT/USPTO rules, patent applications are typically confidential for **18 months** from priority date. Applications filed in late 2025 or 2026 would not normally publish until mid-2027 to mid-2028. Refract claims **zero patent clearance**. |
| **Author Pages & Personal GitHub** | `https://yuma-ichikawa.github.io/` (+ `software.html`), GitHub API `users/Yuma-Ichikawa/repos`, web search on co-authors (`Naoya Takagi`, `Takumi Nakagawa`, `Yuzi Kanazawa`, `Akira Sakai`) | Direct HTML fetch (`yuma-ichikawa.github.io`, `software.html`); `api.github.com/users/Yuma-Ichikawa/repos?per_page=100` (20 repos); web search `"PHOTON" ("Naoya Takagi" OR "Takumi Nakagawa" OR "Yuzi Kanazawa" OR "Akira Sakai") (github OR arxiv OR huggingface OR patent)` | **Negative result for PHOTON code/conversion:** Ichikawa's site lists P1 (ACL 2026 Oral) with **no Code link** (unlike `OneComp`, `QQA4CO`, `CRA4CO`, `CPRA4CO`, `min-max-game-replica`). Latest listed paper is `arXiv:2604.11155`; no conversion paper or PHOTON repo among all 20 personal repos. Co-author searches return only P1/P2. | **Absence of evidence** of official public author code as of 2026-12-08. |
| **Official Corporate GitHub (`FujitsuResearch`)** | GitHub API `orgs/FujitsuResearch/repos` (pages 1 & 2, all 112 public repos) + branch checks on `vllm` and `llama.cpp` | `api.github.com/orgs/FujitsuResearch/repos?per_page=100&page=1,2`; `repos/FujitsuResearch/vllm/branches`; `repos/FujitsuResearch/llama.cpp/branches` | **Negative result:** 0 PHOTON architecture or conversion repos among all 112 public repos. `FujitsuResearch/OneCompression` (updated 2026-12-07) is for quantization (QEP/GPTQ/DBF), not PHOTON conversion. `vllm` has only `main`; `llama.cpp` has `master`, `feature/fix-one-chunk-mem-access`, `perf/q5sve` (no PHOTON branches). | **Absence of evidence** of an official FujitsuResearch GitHub release; private/enterprise Kozuchi repos are not observable. |
| **Hugging Face Official & Public Listings** | HF Hub API (`author=Fujitsu`, `author=FujitsuResearch`, `search=Fujitsu`, `search=Kozuchi`, `search=PHOTON`) | `huggingface.co/api/models?author=Fujitsu`, `author=FujitsuResearch`, `search=Fujitsu`, `search=Kozuchi`, `search=PHOTON` | **Negative result for official checkpoints:** `author=Fujitsu` lists only 3 models (`AugCode`, `pytorrent`, `QViC-MF-7B`); `author=FujitsuResearch` returns `[]`; `search=Kozuchi` returns `[]`; `search=PHOTON` returns only third-party `Kiyo1130/Inkling2-mini-unlock-PHOTON` (V4 — **not inspected**) and unrelated diffusion/NLP models. Zero official Fujitsu PHOTON 35B A3B or converted Laguna/Inkling checkpoints found. | **Absence of evidence** on public Hugging Face Hub; P4 describes customer PoC trials starting 2026-12-04 rather than open-weight release. |
| **Official Fujitsu Press Pages (P3/P4)** | `global.fujitsu/en-global/pr/news/2026/12/04-02`, `ja-jp/pr/news/2026/12/04-02`, `202606-photon-architecture` | Direct `curl` fetch (sandboxed) | **Blocked by anti-bot gate:** Returned Vercel Security Checkpoint HTML; not bypassed. Supplemented with public search-indexed coverage and Mandate §14 seed. | Direct full-text verification of exact P4 footnote phrasing remains an **open verification item** if a human owner supplies the raw press-release text. |

### 2.2 Epistemic Rule: Absence of Evidence ≠ Proof of Unavailability

Nothing in §2.1 proves that Fujitsu has not filed patents, written an internal conversion paper, or distributed private Kozuchi checkpoints to PoC partners. It establishes only that as of **2026-12-08**, **no official public conversion specification, patent disclosure, reference codebase, or official PHOTON checkpoint is publicly locatable via the queried open channels**. Refract must therefore treat Transformer-to-PHOTON conversion as an **open, unvalidated independent research problem**.

---

## 3. Comparative Prior Art (Verified Primary Literature)

Because Fujitsu has not published its conversion method, Refract's C1–C3 hypotheses draw on verified peer-reviewed literature across hierarchical LMs and Transformer-to-subquadratic architectural conversion:

1. **Block Transformer (`arXiv:2406.02657v2`, Ho et al., 2024 — Section 3.7 & Appendix P):**
   - **Direct precedent for hierarchical uptraining:** Demonstrates converting a pretrained vanilla Transformer into a 1-level global-to-local Block Transformer with near-full performance recovery in **~10% of original pretraining steps**, outperforming random initialization.
   - **Verified initialization findings (Appendix P):** (a) Splitting the pretrained Transformer's layer stack **in half** and assigning each half to the block decoder and token decoder outperforms reusing identical layers in both; (b) initializing input block embeddings as the **average of token embeddings within the block** outperforms random initialization.
   - **Gap to PHOTON:** Block Transformer has depth $L=1$, no multi-level bottom-up contextual encoders $\mathcal{E}^{(l)}$ ($l \ge 1$), no multi-level top-down reconstruction chain, and no **recursive consistency** requirement for RecGen.
2. **MEGABYTE (`arXiv:2305.07185`, Yu et al., 2023) & H-Net (`arXiv:2507.07955`, Hwang et al., 2025):**
   - Fixed-patch (MEGABYTE) and dynamic-chunking (H-Net) hierarchical models trained from scratch. Dynamic chunking is explicitly out of scope for Refract's baseline acceptance (Mandate §3) and deferred until fixed-chunk conversion is proven or refuted.
3. **MOHAWK (`arXiv:2408.10189`, Bick et al., 2024 — NeurIPS 2024):**
   - Progressive **3-stage distillation** from a pretrained Transformer teacher to a subquadratic student (Mamba-2): Stage 1 matrix/operator alignment, Stage 2 layer-wise hidden-state alignment, Stage 3 end-to-end weight-transfer + KL logit distillation. Shows that decoupling local operator matching from end-to-end LM recovery cuts required tokens dramatically compared to naive end-to-end continued pretraining.
4. **The Mamba in the Llama (`arXiv:2408.15237`, Wang et al., 2024):**
   - Reuses pretrained linear projection weights ($W_Q, W_K, W_V, W_O$, MLPs) from a pretrained Transformer (Llama 3) to initialize a non-Transformer/hybrid architecture, followed by logit distillation + supervised fine-tuning to preserve chat/instruction quality.
5. **LoLCATs (`arXiv:2410.10254`, Zhang et al., 2024) & SUPRA (`arXiv:2405.06640`, Mercat et al., 2024):**
   - **LoLCATs:** Two-step conversion — (1) attention-transfer MSE training of small parameter-efficient adapters while freezing the rest of the model, followed by (2) LoRA recovery.
   - **SUPRA:** Continued pretraining with mild architectural modification to convert quadratic softmax attention into linear attention while preserving pretrained knowledge.

---

## 4. Falsifiable Technical Hypotheses for Tracks C1–C3

> **CRITICAL DISCLAIMER:** Every hypothesis below is an **original Refract research hypothesis** formulated for controlled small-scale testing. None of these is claimed to be Fujitsu's unpublished Kozuchi PHOTON conversion algorithm.

### 4.1 Core Hypotheses (H1–H6)

Each hypothesis states a concrete mechanism, a measurable prediction, and an explicit **falsification criterion**.

| ID | Refract Hypothesis | Mechanism to Test in C1–C2 | Falsification Criterion |
|---|---|---|---|
| **H1 (Layer Partitioning)** | Partitioning a pretrained $N$-layer dense Transformer into PHOTON's bottom-up encoders $\mathcal{E}^{(l)}$ and top-down local decoders $\mathcal{G}^{(l)}$ preserves substantially more pretrained representation capacity than random initialization, and **contiguous depth-ordered splits** (early layers -> bottom-up encoders, middle/deep layers -> coarsest contextual encoder, late layers -> top-down local decoders) outperform naive cyclic/interleaved or duplicated-layer assignments. | On a dense $N$-layer model (e.g., $N=30$ or $N=32$) converted to an $L=2$ PHOTON hierarchy ($C_1=4, C_2=4$ or $L=1, C_1=4$ first as a stepping stone), compare: (a) **Depth-ordered partition** (e.g., for $L=1$: first $N_e$ layers -> global encoder, last $N_d$ layers -> local decoder; for $L=2$: early -> $\mathcal{E}^{(1)}$, middle -> $\mathcal{E}^{(2)}$, upper-middle -> $\mathcal{G}^{(2)}$, final -> $\mathcal{G}^{(1)}$); (b) **Coarse-heavy partition** (allocating >50% of pretrained layers to the coarsest level where long-range reasoning lives); (c) **Duplicated-weight init** (Block Transformer Appendix P found splitting outperformed duplicating). | Falsified if depth-ordered / coarse-heavy partitions fail to beat randomly initialized PHOTON stacks of identical shape after equal training FLOPs, or if splitting underperforms duplicating by >0.05 NLL. |
| **H2 (Learned Chunker & Converter Adapters)** | Inserting lightweight, **variance-preserving / mean-pool-initialized** Context Chunkers ($\mathcal{C}^{(l)}$) and Context Converters ($\mathcal{U}^{(l)}$) bridges the interface mismatch between pretrained Transformer stacks without causing immediate gradient explosion or representation collapse. | Compare chunker initializations: (a) **Mean-pool + linear residual** (generalizing Block Transformer Appendix P's mean-embedding init to hidden states: linear projection initialized to average the $C_l$ concatenated vectors into $d_{\text{core}}$); (b) **Concat-projection** (matching P1's level-1 chunker via down-projected/SVD-compressed token embeddings or learned projection); (c) **Random Xavier/Kaiming init**. For converters $\mathcal{U}^{(l)}$ producing $R_l$ conditioning prefix vectors: compare near-identity/orthogonal linear split vs. MLP vs. random init. | Falsified if structured mean-pool/residual adapter initialization yields no faster convergence or lower final validation NLL than random adapter initialization at fixed warmup budget. |
| **H3 (Pretrained Initialization vs. From-Scratch Compute Efficiency)** | Warm-starting a PHOTON model from a pretrained dense Transformer achieves a target validation NLL/PPL using **$\le 20\%$ of the training tokens/FLOPs** required to train an identically shaped PHOTON model from scratch, whereas **zero-training initialization alone** fails catastrophically (confirming a mechanically reshaped checkpoint is not a valid conversion). | Evaluate Arm A (zero-training init) immediately, then train Arm C (converted) and Arm D (random-init PHOTON of identical parameter count and config) on identical data streams with identical FLOP budgets (e.g., 10M, 50M, 200M, 500M tokens on M5 Max). | Falsified if (i) converted PHOTON does not maintain a statistically meaningful NLL advantage over scratch PHOTON across the compute curve, or (ii) recovery requires >50% of scratch compute without reaching within an acceptable PPL margin of the teacher. |
| **H4 (Staged Latent Alignment, Logit Distillation & Recursive Consistency)** | A **staged distillation objective** (inspired by MOHAWK/LoLCATs, adapted to PHOTON) outperforms direct next-token cross-entropy continued pretraining alone, AND explicitly adding P1's **recursive-consistency cosine distance loss ($\alpha > 0$)** during Stage 2/3 is **necessary** to prevent severe RecGen drift on converted weights. | **Stage 1 (Adapter Calibration):** Freeze pretrained stacks; train only chunkers $\mathcal{C}^{(l)}$, converters $\mathcal{U}^{(l)}$, and dimension adapters using teacher hidden-state MSE/cosine alignment + KL logit distillation. **Stage 2 (Joint Distillation):** Unfreeze all weights; optimize $\mathcal{L} = \lambda_{\text{CE}}\mathcal{L}_{\text{NLL}} + \lambda_{\text{KL}}\mathcal{L}_{\text{KL}}(p_{\text{teacher}} \| p_{\text{student}}) + \alpha \mathcal{L}_{\text{rec}}$. Compare $\alpha = 0$ vs. $\alpha \in \{0.1, 0.25, 0.5\}$ specifically on **RecGen vs. HierGen KL divergence and PPL drift**. | Falsified if staged distillation fails to beat pure NLL continued pretraining at matched FLOPs, or if $\alpha > 0$ fails to reduce RecGen-vs-HierGen divergence without unacceptable HierGen PPL degradation. |
| **H5 (Selective Freezing & Learning-Rate Curriculum)** | Freezing pretrained Transformer blocks during initial adapter warmup (Stage 1) prevents catastrophic forgetting caused by large random gradients from newly inserted chunkers/converters; subsequently unfreezing with **differential learning rates** (higher LR on adapters, lower LR on pretrained blocks) recovers global-to-local coordination better than either permanent freezing or immediate full unfreezing. | Compare: (a) **Permanent freeze** (train adapters only — tests pure adapter expressivity ceiling); (b) **Immediate full unfreeze** (single-stage); (c) **Freeze-then-unfreeze** with 5–10% warmup steps and 10× LR ratio (adapters vs. backbone). | Falsified if permanent freezing already matches full unfreezing (great — cheaper conversion!) OR if freeze-then-unfreeze fails to outperform immediate full unfreezing on both perplexity and instruction retention. |
| **H6 (Dense-First Discipline Before MoE)** | Architectural conversion challenges unique to PHOTON (hierarchical chunking, RoPE stride mismatch, global attention loss, RecGen drift) must be isolated and quantified on **dense Transformers first**; attempting MoE conversion before dense conversion succeeds introduces confounding router collapse (experts trained on token-level distributions receive compressed chunk-level latents) and makes attribution impossible. | Complete C1–C3 strictly on dense open-weight models (§5). Gate any future MoE conversion track (C4+) on achieving verified dense conversion with quantified quality/drift/throughput metrics. | N/A (methodological gate). If dense conversion fails to meet quality criteria even after staged distillation, MoE conversion must not be pursued under the same naive scheme. |

### 4.2 Detailed Technical Risk & Failure-Mode Matrix

| Risk Domain | Architectural Root Cause in Transformer -> PHOTON Conversion | Observable Failure Signature | Planned Investigation / Mitigation in C1–C2 |
|---|---|---|---|
| **1. Positional Encoding & RoPE Stride Mismatch** | Pretrained dense Transformers apply RoPE at token indices $t \in \{0,\dots,T-1\}$. In PHOTON: (a) level-$l$ encoder operates on compressed positions $m \in \{0,\dots,M_l-1\}$ where 1 step spans $\prod_{k=1}^l C_k$ tokens (e.g., $4\times$ or $16\times$ coarser); (b) local decoders $\mathcal{G}^{(l)}$ operate only on tiny chunk-local windows $0 \dots (R_l + C_l - 1)$ (e.g., 5–8 positions) and never see global positions. | Encoder layers mis-attend to long-range chunks because RoPE angles rotate $4\times$–$16\times$ too slowly relative to token distance; local decoders overfit to low-frequency RoPE offsets and lose positional sensitivity. | Test three RoPE policies in C1/C2: (i) unmodified index $0..M_l-1$; (ii) **stride-scaled RoPE** on encoders (multiplying position index by chunk stride $S_l = \prod_{k=1}^l C_k$, or inversely scaling $\theta_{\text{base}}$); (iii) YaRN-style frequency scaling (following P1 App. C.4 which applies YaRN only to encoder-side stacks). Measure long-context PPL decay at 512 -> 2048 -> 8192. |
| **2. Token Embedding & Dimension Mismatch** | P1's native PHOTON uses narrow encoder token embeddings ($d_0 = d_{\text{core}} / C_1$, concatenated to $d_{\text{core}}$) and separate full-width decoder token embeddings ($d_{\text{core}}$), whereas pretrained dense Transformers (e.g., SmolLM2, Qwen3) have a single `vocab_size × d_model` embedding table, often **weight-tied** to `lm_head`. | Breaking tied embeddings or truncating/concatenating embeddings destroys lexical semantics immediately; keeping full-width $d_{\text{model}}$ for both encoder and decoder adds parameter overhead if not carefully shared or projected. | Compare: (a) **Shared pretrained embedding** with a learned linear/mean-pool chunker mapping $C_1 \times d_{\text{model}} \to d_{\text{model}}$ (preserves lexical space and `lm_head` weight tying); (b) **SVD/PCA-compressed encoder embedding** ($d_{\text{model}} \to d_0$) + full pretrained decoder embedding. Quantify exact param delta and quality delta. |
| **3. Global Attention Loss** | In a vanilla dense Transformer, every layer can attend directly to any prior token (e.g., exact needle/identifier copy in layer 20). In PHOTON, lower-level decoders have **strictly bounded local attention** ($R_l + C_l$); all cross-chunk information MUST flow through the compressed coarse latent bottleneck and converter prefix ($R_l$ vectors). | Sharp degradation on exact-copy, multi-needle retrieval, code identifier recall, and arithmetic tasks even when average WikiText PPL looks reasonable. (Likely more severe for uniform global-attention dense models than hybrid sliding-window models like Laguna/Inkling.) | Include **synthetic needle-in-a-haystack / copy / key-value recall probes** alongside WikiText/FineWeb PPL in C2/C3 so bottleneck information loss cannot hide behind average perplexity. Sweep converter prefix length $R_l \in \{1, 2, 4\}$ and hierarchy depth $L=1$ vs. $L=2$. |
| **4. RecGen Recursive Drift** | Pretrained Transformer layers were never trained for top-down decoder reconstructions $\hat{Z}^{(l)}$ to match bottom-up encoder states $Z^{(l)}$ (P1 Theorem B.6). Even if teacher-forced HierGen PPL converges, RecGen can diverge exponentially over multi-chunk rollouts. | HierGen produces coherent text while RecGen degenerates into repetition or gibberish after 4–16 chunks; cosine distance $D(\hat{Z}^{(l)}, Z^{(l)})$ grows with generation horizon. | Measure **HierGen and RecGen independently** on every checkpoint. Log per-chunk cosine distance $D(\hat{Z}^{(l)}, Z^{(l)})$, KL divergence between HierGen and RecGen next-token distributions, and open-ended generation length before divergence. Test $\alpha = 0$ vs. $\alpha > 0$ ablation. |
| **5. Instruction / Chat Preservation** | Continued pretraining or pure corpus distillation on an instruction-tuned model can erase chat formatting, refusal boundaries, and multi-turn instruction following ("alignment tax" / catastrophic forgetting). | Converted `-Instruct` model achieves decent base PPL but fails chat templates, ignores system prompts, or loses zero-shot QA/IFEval accuracy. | Test paired **Base + Instruct** checkpoints (e.g., `SmolLM2-135M` and `SmolLM2-135M-Instruct`): test (a) converting `-Instruct` directly with mixed instruction+pretraining distillation data vs. (b) converting `-Base` first and applying matched SFT/distillation. Report instruction-following retention explicitly. |
| **6. MoE Expert Routing Collapse (Deferred to Post-Dense)** | MoE routers in models like Laguna S 2.1 (256 experts) or Inkling 2 Small (384 experts) are calibrated to token-level hidden distributions. Feeding chunk-aggregated latents or converter prefixes into pretrained routers can cause load imbalance or dead experts. | Expert entropy collapse, severe routing load skew, or sudden perplexity spikes when coarse chunks pass through pretrained MoE FFN blocks. | **Explicitly deferred until dense C1–C3 succeeds.** Documented here so future MoE experiments test router auxiliary load-balancing loss and router-only warmup before unfreezing experts. |

---

## 5. Candidate Tiny Open-Weight Dense Baseline Models & Apple Silicon Feasibility

### 5.1 Verified Open-Weight Dense Candidates (Inspected via HF API & `config.json`, 2026-12-08)

All candidates below are **ungated**, **dense** (non-MoE), **RoPE-based**, and verified **Apache 2.0** licensed directly from Hugging Face Hub metadata:

| Candidate Model (HF Repo) | Pinned Commit SHA (2026-12-08) | Verified License | Exact Total Params (`safetensors`) | Arch Family | Layers | `hidden_size` | `intermediate_size` | Q / KV Heads (`head_dim`) | Vocab Size | Max Context (`rope_theta`) | Tied Emb | Paired `-Instruct`? |
|---|---|---|---|---|---:|---:|---:|---|---:|---|---|---|
| **`HuggingFaceTB/SmolLM2-135M`** *(Recommended Primary)* | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | **Apache-2.0** | **134,515,008** (~135M) | `LlamaForCausalLM` | 30 | 576 | 1536 | 9 / 3 (64) | 49,152 | 8,192 (`100000`) | Yes | Yes (`SmolLM2-135M-Instruct`, SHA `12fd25f7...`, Apache-2.0) |
| **`HuggingFaceTB/SmolLM2-360M`** *(Recommended Secondary / Scale-Up)* | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | **Apache-2.0** | **361,821,120** (~362M) | `LlamaForCausalLM` | 32 | 960 | 2560 | 15 / 5 (64) | 49,152 | 8,192 (`100000`) | Yes | Yes (`SmolLM2-360M-Instruct`, SHA `a10cc151...`, Apache-2.0) |
| **`Qwen/Qwen2.5-0.5B`** | `060db6499f32faf8b98477b0a26969ef7d8b9987` | **Apache-2.0** | **494,032,768** (~494M) | `Qwen2ForCausalLM` | 24 | 896 | 4864 | 14 / 2 (64) | 151,936 | 32,768 (`1000000`) | Yes | Yes (separate `-Instruct` repo) |
| **`Qwen/Qwen3-0.6B` / `Qwen3-0.6B-Base`** *(Recommended Arch-Diversity Check)* | `c1899de289a04d12100db370d81485cdf75e47ca` / `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | **Apache-2.0** | **751,632,384** (~596M non-tied / 752M safetensors) | `Qwen3ForCausalLM` | 28 | 1024 | 3072 | 16 / 8 (128) | 151,936 | 40,960 (`1000000`) | Yes | Yes (`Qwen3-0.6B` is post-trained; `Qwen3-0.6B-Base` is base) |
| **`EleutherAI/pythia-160m`** *(Control: Untied Emb, Partial RoPE)* | `50f5173d932e8e61f858120bcb800b97af589f46` | **Apache-2.0** | **212,654,688** (162M excl. tied diff) | `GPTNeoXForCausalLM` | 12 | 768 | 3072 | 12 / 12 (64) | 50,304 | 2,048 (`rotary_pct=0.25`) | **No** | No official instruct |

### 5.2 Selection Rationale

1. **Primary C1/C2 Baseline: `HuggingFaceTB/SmolLM2-135M` + `SmolLM2-135M-Instruct`**
   - **Architecture match:** Uses `LlamaForCausalLM` (RMSNorm, SwiGLU, GQA, RoPE) — the exact transformer block family used in P1's main 600M/900M/1.2B PHOTON models.
   - **Clean layer partitioning:** 30 layers partition cleanly for both $L=1$ (e.g., 15+15 or 18+12) and $L=2$ (e.g., 6+12+6+6 or 8+8+7+7 across $\mathcal{E}^{(1)}, \mathcal{E}^{(2)}, \mathcal{G}^{(2)}, \mathcal{G}^{(1)}$).
   - **8,192-token native context:** Long enough to test long-context RoPE behavior and chunk compression ($8192 / 16 = 512$ coarse states at $C=(4,4)$) without requiring external context extension first.
   - **Small vocabulary (49,152):** Keeps logit distillation KL computation fast and memory-light (unlike Qwen's 151,936 vocab, which increases logit tensor memory by $3.1\times$).
   - **Paired Base & Instruct:** Directly enables controlled instruction-preservation testing under the same Apache 2.0 license.
2. **Secondary Validation (C2/C3 Scale & Architecture Check): `HuggingFaceTB/SmolLM2-360M` (32 layers, 362M params) and `Qwen/Qwen3-0.6B-Base`**
   - Tests whether conversion findings on 135M generalize to a 32-layer power-of-two stack (`SmolLM2-360M`) and to Qwen3-style blocks with QK-Norm and 40K context (`Qwen3-0.6B-Base`, matching P1 Appendix C.6's Qwen3 backbone choice).

### 5.3 Compute Feasibility on Local Apple Silicon Hardware

Verified local host hardware (via `sysctl`, 2026-12-08):
- **SoC:** **Apple M5 Max**
- **CPU Cores:** **18**
- **Unified Memory:** **128 GiB** (`137,438,953,472` bytes)

**Memory Footprint Estimate (Teacher + Student Co-Resident for Offline Distillation in C2):**

| Model | Weights (BF16) | Student Weights + Grads + AdamW FP32 States (~16 B/param) | Frozen Teacher Weights (BF16) | Peak Activations + Logits (est. batch 4, seq 2048, grad ckpt) | Total Unified Memory Est. | Feasibility on 128 GiB M5 Max |
|---|---:|---:|---:|---:|---:|---|
| **`SmolLM2-135M`** | ~0.27 GB | ~2.2 GB | ~0.27 GB | ~2–4 GB | **~5–7 GB** | **Trivially feasible** (leaves >115 GiB headroom; rapid multi-ablation sweeps) |
| **`SmolLM2-360M`** | ~0.72 GB | ~5.8 GB | ~0.72 GB | ~4–8 GB | **~11–15 GB** | **Comfortably feasible** for full C2/C3 validation |
| **`Qwen3-0.6B-Base`** | ~1.50 GB | ~12.0 GB | ~1.50 GB | ~8–14 GB (152K vocab logits) | **~22–28 GB** | **Feasible** with chunked/top-k KL loss or gradient checkpointing |

**Offline Tooling Boundary (Mandate §2):** Training and distillation experiments in C2 may run in an isolated offline research harness (outside Refract's production runtime build) and export converted weights into Refract's versioned checkpoint format (`G1-MODELIO`) for inference parity, drift, and throughput evaluation in C3. Offline research tooling **must never** become a dependency of the Zig/Metal `refract` engine.

---

## 6. Strict Evaluation Criteria & C1–C3 Research Plan

### 6.1 Mandatory Experimental Comparison Arms

Every C2 conversion study MUST run and report all five arms under identical tokenizer, evaluation splits, and hardware/seed logging:

1. **Arm 0 — Unmodified Dense Teacher Baseline:** Original open-weight Transformer (`SmolLM2-135M` / `-Instruct`) evaluated verbatim. Establishes quality ceiling and baseline Transformer KV-cache/throughput reference.
2. **Arm A — Zero-Training Initialized PHOTON (Sanity & Anti-Spoofing Control):** Pretrained weights partitioned/initialized into PHOTON without any gradient steps. **Expected outcome:** Severe perplexity degradation / incoherent output. Formally proves that mechanically reshaping or relabeling Transformer weights is **not** a valid PHOTON conversion (Mandate §14).
3. **Arm B — Calibrated / Distilled Frozen-Backbone PHOTON (Adapter-Only):** Pretrained stacks frozen; only chunkers $\mathcal{C}^{(l)}$, converters $\mathcal{U}^{(l)}$, and lightweight adapters trained via hidden-state + KL distillation. Measures the expressivity ceiling of non-destructive adapter conversion.
4. **Arm C — Staged Distilled + Continued-Pretraining PHOTON (Full Conversion Candidate):** Stage 1 adapter warmup -> Stage 2/3 full-parameter distillation + token NLL + recursive-consistency loss ($\alpha \ge 0$), swept across explicit token budgets (e.g., 10M, 50M, 200M, 500M tokens).
5. **Arm D — Randomly Initialized From-Scratch PHOTON (Matched-Compute Control):** Identical PHOTON parameter count and hierarchy trained from random initialization using the **exact same token budget and total FLOPs** as Arm C. Proves whether conversion genuinely transfers pretrained knowledge beyond what the same compute achieves from scratch.

### 6.2 Mandatory Metrics & Separation Rules

1. **Language Modeling Quality (Token-Only):** Report **token-only negative log-likelihood (NLL) and perplexity (PPL)** on held-out validation splits (e.g., WikiText-2/103, FineWeb-Edu held-out) at multiple context lengths (512, 2048, 4096, 8192). **Never** blend recursive-consistency loss into perplexity (Mandate §6).
2. **HierGen vs. RecGen Independence:** Always report **HierGen** and **RecGen** separately:
   - Teacher-forced HierGen NLL/PPL does **not** prove RecGen quality.
   - Report RecGen multi-chunk rollout quality, per-level recursive cosine distance $D(\hat{Z}^{(l)}, Z^{(l)})$, and KL divergence between HierGen and RecGen next-token distributions as a function of generation horizon.
3. **Global-Attention & Copy Probes:** Report accuracy on exact-copy / passkey / key-value retrieval probes across chunk boundaries (lengths 512–8192) to expose bottleneck information loss invisible in average PPL.
4. **Instruction Retention (on `-Instruct` pair):** Report zero-shot QA (e.g., HellaSwag, ARC-Easy, SciQ, matching P1 Table 2/9) plus structured instruction/chat-format adherence before and after conversion.
5. **Compute & Efficiency Accounting:** Report total conversion tokens, wall-clock time on M5 Max, and exact FLOPs alongside Arm D. When evaluating inference speed/memory in C3 (on Refract's verified Metal runtime after G4/G6):
   - Report **single-request (`concurrency=1`)** TTFT, ITL p50/p95, and tok/s **separately** from **concurrent aggregate throughput** (`concurrency=2,4,8,...`).
   - Report **cold-cache vs. prefix-cache-hit** separately; never cite aggregate 90%-cache-hit throughput as interactive speedup.
   - Compare only at **matched precision** (e.g., FP16/BF16 vs. FP16/BF16) and disclose any quantization differences.

### 6.3 Negative-Result Reporting & Non-Compatibility Rule

- **Negative results are first-class deliverables:** If Arms B and C fail to beat Arm D (scratch PHOTON) at matched compute, fail to recover acceptable PPL relative to Arm 0, or suffer unfixable RecGen collapse, C2/C3 MUST record the exact failure metrics, loss curves, and compute budgets in `research/CONVERSION_RESULTS.md` rather than loosening criteria or cherry-picking outputs.
- **No mechanical reshaping:** A Transformer checkpoint with relabeled metadata or mechanically reshaped weights without verified hierarchical execution and quality validation MUST be rejected.
- **No Fujitsu compatibility claims:** Even if C1–C3 achieves strong conversion on `SmolLM2-135M`, Refract MUST describe the result strictly as an **independent Refract experimental conversion method** — never as compatible with Fujitsu Kozuchi PHOTON checkpoints or equivalent to Fujitsu's unpublished conversion pipeline.

### 6.4 Phased Roadmap (C1 -> C3)

| Track Phase | Dependencies | Deliverable | Exit Criteria |
|---|---|---|---|
| **C0-CONV (Done)** | None | `research/CONVERSION.md`, `research/sources_conversion.md` | P4 audited & tagged vendor-unverified; negative searches logged; hypotheses H1–H6 falsifiable; Apache-2.0 tiny dense baseline selected; zero contamination of G0 spec |
| **C1-PROTO** | `C0-CONV`, `G0-SPEC` (approved tensor contracts) | `research/CONVERSION_DESIGN.md` | Exact tensor mapping from `SmolLM2-135M` (`LlamaForCausalLM`) to Refract PHOTON schema ($L=1$ stepping stone + $L=2$ target); exact loss formulas, RoPE scaling variants, data splits, and FLOP-matching calculator |
| **C2-EXP** | `C1-PROTO`, `G1-MODELIO` | Isolated offline conversion harness + raw JSON/CSV training logs & exported Refract checkpoints | All 5 arms (0, A, B, C, D) executed on M5 Max with fixed seeds, raw logs, $\alpha$ sweep, and negative results preserved |
| **C3-EVAL** | `C2-EXP` (+ optional `G4-PARITY`/`G6-PERF` for Metal throughput) | `research/CONVERSION_RESULTS.md` | Full quality, copy-probe, instruction-retention, RecGen drift, and (when runtime ready) Metal memory/throughput comparison; explicit verdict on H1–H6 and whether MoE investigation (C4) is warranted |
