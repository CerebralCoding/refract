# PHOTON Paper Discrepancy Ledger

- **Audit date**: 2026-12-08
- **Normative source**: P1 — ACL 2026 Long Papers (`aclanthology.org/2026.acl-long.1778.pdf`, pp. 38365–38383)
- **Compared preprints**: P2 v1 (`arXiv:2512.20687v1`, 2025-12-22) and P2 v2 (`arXiv:2512.20687v2`, 2026-01-08)
- **Clean-room scope**: Derived solely from primary papers P1, P2, and published adjacent baselines (Block Transformer `arXiv:2406.02657`). Zero inspection of V1–V4 or Mote.

---

## 1. Summary Discrepancy Register

| ID | Category | Location (P1) | Summary | Status / Resolution |
|---|---|---|---|---|
| **D-1** | Table typo / ambiguity | Table 18 (1.2B PHOTON), Table 15 (1.2B Block) | Table 18 lists converter labels `in d=9728, out d=2432` and `in d=2432, out d=2432` despite `1920`-wide stacks and `Params = 7,376,640` each. Table 15 lists `in d=2048, out d=2048` and `d=1664`. | **Resolved mathematically (§3)**: Unique consistent shape is `in d=1920, out d=1920, R=2` (`7,376,640 = 2*1920^2 + 2*1920`); labels are LaTeX editing typos. |
| **D-2** | Underspecified module structure | Tables 16–18 (`Ctx Chunker (l=2)`) | Listed params equal $4D^2 + 5D$ (`11,083,904` / `12,854,016` / `14,755,200`) rather than bare `Linear(4D, D, bias=True)` ($4D^2 + D$). | **Resolved with configurable default (§4.1)**: `rmsnorm_linear` (RMSNorm($4D$) + Linear($4D\to D$, bias=True)) matches $4D^2+5D$ exactly; `pos_linear` & `linear` also supported. |
| **D-3** | Shift, causal input & HierGen schedules | §2.1.2, §2.3.2, App. B.2, App. C.3, Table 6 | §2.1.2 writes generic $U_{g-1}^{(l)} = \mathcal{U}_\theta^{(l)}(\hat{X}_{g-1}^{(l)})$ and $\hat{X}_{<j}^{(l-1)}$ inside $\mathcal{G}_\theta^{(l)}$, and P1 uses "HierGen" for both eager per-chunk teacher-forced execution (§2.3.2, App. C.3) and formal meta-context-granular Def. B.2 (App. B.2). | **Resolved normatively (§4.2)**: Single shift at $l=L$, direct tree expansion at $l<L$, T1 Eager Teacher-Forced HierGen (`.hier_gen`, normative) vs. Formal Def. B.2 Meta-Context HierGen (`.hier_gen_meta`, optional diagnostic) vs. hat-fed RecGen; generalized $L\ge 3$ Theorem B.6 condition documented. |
| **D-4** | Loss domain & reduction | §2.2 Eq. (1) vs Tables 16–18 & Fig. 5 | Eq. (1) sums $l=1\dots L$, but at $l=1$, $D_0^{\text{enc}} = D/4 \neq D = D_0^{\text{dec}}$ (ill-typed cosine similarity). Eq. (1) writes $\sum_{g=1}^{M_l}$ without $1/M_l$, whereas Fig. 5 starts at $\sim 0.85$–$0.95$ (mean reduction). | **Resolved (§4.3)**: Active levels $\mathcal{S} = \{2,\dots,L\}$ when $D_0^{\text{enc}} \neq D_0^{\text{dec}}$; mean reduction over positions, chunks, and active levels. |
| **D-5** | Parameter accounting omission | §2.1.2 vs Tables 16–18 | Learned starting latent $\hat{X}_0^{(L)} \in \mathbb{R}^{D_L}$ described in §2.1.2 does not appear as a row in Tables 16–18 totals (`646,399,104` / `907,162,368` / `1,229,531,520`). | **Resolved (§4.4)**: Config flag `start_latent_mode = learned` (default, $+D_L$ params) or `zeros` (exact Table 16–18 scalar match). |
| **D-6** | Prose / citation inaccuracies | §3.1, §3.2, Limitations, App. C.4, D.1, D.2 | Informal prose in §3.2 says HierGen re-encodes "at every step"; §3.1 says "both model sizes"; Limitations says "largest model contains 1.2 billion"; App. D.1 claims increasing $\alpha$ "generally improves" accuracy (contradicts Fig. 4); App. C.4 has `YaRN (?)`. | **Documented (§5)**: Non-normative prose/typo errata; normative contracts follow equations and empirical tables/plots. |
| **D-7** | Unpublished 2.4B schema | App. C.6, Table 9 | Reports 2.4B Qwen3-based PHOTON trained on 664B RefinedWeb, context 4096, without per-module layer/dim breakdown. | **Deferred**: Out of baseline G1–G5 scope until core LLaMA-PHOTON milestones pass. |

---

## 2. Revision History: P2 (arXiv v1 & v2) vs. P1 (ACL 2026)

| Dimension | P2 v1 (`2512.20687v1`, 2025-12-22) | P2 v2 (`2512.20687v2`, 2026-01-08) | P1 (`2026.acl-long.1778`, July 2026) |
|---|---|---|---|
| **Length & structure** | 12 pp. (main + App. A) | 17 pp. (main + App. A–C) | 19 pp. (pp. 38365–38383; main + App. A–D + ACL Checklist) |
| **Learning objective** | Three terms: $\mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}} + \beta \mathcal{L}_{\text{context}}$ ($\beta=0$ in experiments); $\mathcal{L}_{\text{rec}}$ normalized by $1/\sum_l M_l C_l D_{l-1}$; $D(\cdot,\cdot)$ unspecified. | **Dropped $\mathcal{L}_{\text{context}}$ ($\beta$)**; two terms $\mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$; $D$ explicitly defined as cosine distance $(1 - \text{CosineSimilarity})$. | Same two-term objective as v2 (Eq. 1). |
| **Recursive Generation (RecGen)** | **Absent**. | **Introduced** (§2.3.3, Fig. 2, Table 2, App. A with Assumption A.1, Defs. A.2–A.4, Lemma A.5, Theorem A.6). | Retained; theory moved to **App. B** (Theorem B.6); added **Table 3** (context length 2048/4096/8192 recursive loss from scratch). |
| **Model scales** | 600M, 1.2B only (no 900M). | Added **900M** across Table 1, Fig. 3, App. C.2 (Tables 5, 8, 11). | Same 600M, 900M, 1.2B in Table 2 & Tables 10–18; added **2.4B Qwen3-based PHOTON** in App. C.6 (Table 9). |
| **Ablations & new experiments** | None. | Added App. B: B.1 ($\alpha$ sweep), B.2 (chunk length $(2,2)$ vs $(4,4)$), B.3 (recursive loss curves + RecGen likelihood caveat). | Moved to **App. C** (C.1–C.3) and added: **§3.3 Table 5** ($N=9$ self-consistency), **C.4 Table 7** (YaRN 2048→8192), **C.5 Table 8** (single-batch latency), **C.6 Table 9** (2.4B RefinedWeb). |
| **Notation & appendices** | Notation inline in §2.1.1; local decoder Eq. uses $M \odot \hat{X}_{I_g^{(l)}}^{(l-1)}$; KV access given as amortized per-token $O(T/C_{\le l}^2)$. | Local decoder Eq. rewritten as autoregressive $\hat{X}_{I_g^{(l)}, j}^{(l-1)} = \mathcal{G}_\theta^{(l)}(U_{g-1}^{(l)}, \hat{X}_{I_g^{(l)}, <j}^{(l-1)}; \mathcal{M}_{R_l, j}^{(l-1)})$; KV access rewritten as cumulative $\sum_l O((T/C_{\le l})^2)$. | Added **Table 1** (notation summary); moved formal index sets & masks to **App. A.1**; clarified throughput counts **output tokens only** in Table 9 caption. |
| **Table typos** | Table 3 truncated Vanilla 1.2B Blocks params to `1,061`; Table 6 omitted commas in `5541120`; `SCiQ` typo; Table 5 (`2048`/`1664`) & Table 7 (`9728`/`2432`) typos present. | Fixed `1,061` → `1,061,775,360` and `5541120` → `5,541,120`. `SCiQ`, Table 9 (`2048`/`1664`), and Table 12 (`9728`/`2432`) typos remain. | Fixed `SCiQ` → `SciQ`. Table 15 (`2048`/`1664`) and Table 18 (`9728`/`2432`) typos **still remain**; introduced broken `YaRN (?)` citation in App. C.4. |

---

## 3. Deep Mathematical Resolution of Table 18 (1.2B Converter Ambiguity — D-1)

### 3.1 Statement of the Ambiguity

P1 Table 18 (p. 38383; identical in P2 v1 Table 7 and P2 v2 Table 12) lists for PHOTON 1.2B (where all four Transformer stacks have `Hidden = 1920`, `Int = 5120`, `Layers = 6`, `atten h = 32`, `kv h = 32`, `head d = 60`):

| Level | Exact Table 18 Label | Listed Params |
|---|---|---:|
| Dec. ($l = 2$) | `Ctx Converter (in d=9728, out d=2432)` | `7,376,640` |
| Dec. ($l = 1$) | `Ctx Converter (in d = 2432, out d = 2432)` | `7,376,640` |
| Total (all rows) | `Total` | `1,229,531,520` |

Note also the companion typo in **Table 15 (Block Transformer 1.2B, p. 38382)** for the exact same `D = 1920` hidden size:
- `Ctx Converter (in d = 2048, out d = 2048)` with Listed Params **`7,376,640`**
- `Embedder (vocab=32000, d=1664)` with Listed Params **`61,440,000`** (note $32000 \times 1664 = 53,248,000$, whereas $32000 \times 1920 = 61,440,000$!).

### 3.2 Exact Cross-Scale Converter Parameter Law

Across all clean tables (600M Tables 13 & 16; 900M Tables 14 & 17), `Ctx Converter` is `Conv1d(in_channels=D, out_channels=R*D, kernel_size=1, bias=True)` with prefix length $R = 2$ (matching Block Transformer's `BaseTokenDecoder.expansion_layer` and P1 Section 2.1.2):

$$P_{\text{conv}}(D_{\text{in}}, D_{\text{out}}, R) = D_{\text{in}} \cdot (R \cdot D_{\text{out}}) + R \cdot D_{\text{out}}.$$

Checking all three scales at $D_{\text{in}} = D_{\text{out}} = D_{\text{core}}$, $R = 2$:
- **600M ($D = 1664$)**: $2 \times 1664^2 + 2 \times 1664 = 5,537,792 + 3,328 = \mathbf{5,541,120}$ (exact match to Tables 13 & 16).
- **900M ($D = 1792$)**: $2 \times 1792^2 + 2 \times 1792 = 6,422,528 + 3,584 = \mathbf{6,426,112}$ (exact match to Tables 14 & 17).
- **1.2B ($D = 1920$)**: $2 \times 1920^2 + 2 \times 1920 = 7,372,800 + 3,840 = \mathbf{7,376,640}$ (exact match to **BOTH** Table 18 converters AND Table 15!).

### 3.3 Exhaustive Candidate Analysis for Table 18

First, verify the non-converter rows of Table 18 ($D = 1920, d_{\text{ff}} = 5120, N = 6, V = 32000$):
- `Embedder (Enc l=1)`: $32000 \times 480 = 15,360,000$ (exact)
- `Ctx Chunker (Enc l=2)`: $4 \times 1920^2 + 5 \times 1920 = 14,745,600 + 9,600 = 14,755,200$ (exact)
- Each `Ctx Encoder` / `Ctx Decoder` ($4\times$): $6 \times (4 \times 1920^2 + 3 \times 1920 \times 5120 + 2 \times 1920) + 1920 = 6 \times 44,240,640 + 1,920 = 265,445,760$ (exact; $4\times = 1,061,783,040$)
- `Embedder (Dec l=1)` + `LM Head`: $2 \times (32000 \times 1920) = 122,880,000$ (exact)
- **Sum of all non-converter rows**: $15,360,000 + 14,755,200 + 1,061,783,040 + 122,880,000 = \mathbf{1,214,778,240}$.
- **Remaining parameter budget in Table 18 Total**: $1,229,531,520 - 1,214,778,240 = \mathbf{14,753,280} = 2 \times \mathbf{7,376,640}$.

Now evaluate every candidate interpretation of the two converter rows:

| Candidate | Dec ($l=2$) Shape | Dec ($l=1$) Shape | Dec ($l=2$) Params | Dec ($l=1$) Params | Total Params | $\Delta$ vs. Table 18 Total | Shape-Valid with 1920 Stacks? |
|---|---|---|---:|---:|---:|---:|---|
| **A (Recommended)** | `in=1920, out=1920, R=2` | `in=1920, out=1920, R=2` | **7,376,640** | **7,376,640** | **1,229,531,520** | **0** | **YES** (exact) |
| **B1 (Literal, $R=2$)** | `in=9728, out=2432, R=2` | `in=2432, out=2432, R=2` | 47,321,856 | 11,834,112 | 1,273,934,208 | $+44,402,688$ | **NO** (1920 $\neq$ 9728, 2432 $\neq$ 1920) |
| **B2 (Literal, $R=1$)** | `in=9728, out=2432, R=1` | `in=2432, out=2432, R=1` | 23,660,928 | 5,917,056 | 1,244,356,224 | $+14,824,704$ | **NO** (1920 $\neq$ 9728, 2432 $\neq$ 1920) |
| **C (Table 15 literal, $R=2$)** | `in=2048, out=2048, R=2` | `in=2048, out=2048, R=2` | 8,392,704 | 8,392,704 | 1,231,563,648 | $+2,032,128$ | **NO** (1920 $\neq$ 2048) |

### 3.4 Origin of the `9728` / `2432` Numbers and Final Recommendation

- Observe that $9728 = 4 \times 2432$ — the concatenated 4-block input width of a `block=4` chunker for an earlier draft model with hidden dimension $D = 2432$ (just as Table 15 retains `2048` from a $D = 2048$ draft and `1664` copied from the 600M Table 13).
- In all three tables (15, 16–18), the numeric `Params` column was populated directly from programmatic parameter counts (`numel()`) of the actual trained $D \in \{1664, 1792, 1920\}$ PyTorch models, while the human-edited LaTeX parenthetical strings in Tables 15 and 18 were not updated.
- **Defensible Resolution**: Adopt **Candidate A** (`in_d = 1920, out_d = 1920, R_l = 2`, `7,376,640` params each, exact total `1,229,531,520`). Because Candidate A is uniquely forced by both tensor dimensionality and exact parameter sums, **no irreconcilable ambiguity remains**; no owner escalation blocker is required unless an explicit decision is sought to deviate from the paper's `numel()`-verified 1920-wide architecture.

---

## 4. Additional Structural & Mathematical Discrepancies (D-2 through D-5)

### 4.1 D-2: `Ctx Chunker (l=2, block=4, linear)` Extra $+4D$ Parameters

Across all three PHOTON tables (16, 17, 18), `Ctx Chunker (block=4, linear)` has exact parameter count:
- 600M ($D=1664$): `11,083,904` $= 4 \times 1664^2 + 5 \times 1664 = 11,075,584 + 8,320$
- 900M ($D=1792$): `12,854,016` $= 4 \times 1792^2 + 5 \times 1792 = 12,845,056 + 8,960$
- 1.2B ($D=1920$): `14,755,200` $= 4 \times 1920^2 + 5 \times 1920 = 14,745,600 + 9,600$

A plain `Linear(4D, D, bias=True)` has $4D^2 + D$ parameters, leaving an exact $+4D = C_2 D$ linear term unaccounted for in the prose of Section 2.1.1. Three clean module decompositions yield **exactly $4D^2 + 5D$**:
1. **`rmsnorm_linear`** (normative Refract default): `RMSNorm(4*D)` ($4D$) $\to$ `Linear(4*D, D, bias=True)` ($4D^2 + D$).
2. **`pos_linear`**: Additive intra-chunk learned positional embedding `pos_emb: [4, D]` ($4D$) $\to$ flatten $\to$ `Linear(4*D, D, bias=True)` ($4D^2 + D$).
3. **`norm_linear_norm`**: `RMSNorm(4*D)` ($4D$) $\to$ `Linear(4*D, D, bias=False)` ($4D^2$) $\to$ `RMSNorm(D)` ($D$).

Because P1 does not specify which of (1)–(3) produced the $+4D$ term (and official code/weights are unavailable), Refract selects `rmsnorm_linear` as its default schema for $l \ge 2$ (matching the exact $C_l D^2 + (C_l + 1) D$ count while normalizing concatenated chunk inputs cleanly) and exposes `chunker_type` in the versioned checkpoint manifest so any variant can be loaded or tested without schema breakage.

### 4.2 D-3: Level-$l$ Shift Notation (§2.1.2) vs. Tree-Aligned Architecture (Figs. 1–2, App. B, Table 6)

P1 contains two subtle notational tensions in Section 2.1.2 (p. 38367):
1. **Per-level shift vs. single top-level shift**: Section 2.1.2 writes $U_{g-1}^{(l)} := \mathcal{U}_\theta^{(l)}(\hat{X}_{g-1}^{(l)})$ generically for all $l \in [L]$. However, if a shift $g-1$ is applied at *both* $l=2$ and $l=1$ for $L=2, (4,4)$, then chunk $k=5$ ($t_{17:20}$, the start of meta-context 2) would be conditioned on $\hat{X}_4^{(1)}$ generated from $\hat{X}_0^{(2)}$ (seeing **zero** tokens of the prompt $t_{1:16}$!), directly contradicting Figure 2 and Appendix B.2 Definitions B.2/B.3 (which state that meta-context $t_{J_{g+1}}$ is decoded conditioned on $X_g^{(L)}$). Applying the 1-unit causal shift **once** at top level $l = L$ and expanding each $\hat{X}_k^{(l)}$ directly to its child chunk $I_k^{(l)}$ for $l < L$ matches Figures 1–2 and Appendix B.2 with zero blind spots.
2. **Latent decoder `<j` inputs (T1 teacher-forced vs. T2 hat-fed)**: Section 2.1.2 writes $\hat{X}_{I_g^{(l)}, j}^{(l-1)} = \mathcal{G}_\theta^{(l)}(U_{g-1}^{(l)}, \hat{X}_{I_g^{(l)}, <j}^{(l-1)})$ with a hat on `<j`, whereas:
   - Under pure hat-fed T2, tokens $t_{21:24}$ inside a $(4,4)$ meta-context could NEVER attend to $t_{17:20}$, contradicting Table 6 where PHOTON $(2,2)$ achieves WikiText PPL **`24.28`** vs. Block Transformer ($C=4$) **`27.25`** (3.0 PPL *better* at the same meta-context length $B=4$!).
   - P1 Appendix C.3 explicitly notes *"standard teacher-forced execution, i.e., HierGen"* and *"the recursive loss decreases even when $\alpha=0$"* — both naturally explained by T1 (feeding encoder states $X_{I_g^{(l)}, <j}^{(l-1)}$ into $\mathcal{G}_\theta^{(l)}$'s residual stream during training and HierGen, and feeding $\hat{X}_{I_g^{(l)}, <j}^{(l-1)}$ during encoder-free RecGen).
   - **Two non-equivalent HierGen schedules in P1**: P1 uses the single name "HierGen" for both (a) **Eager Teacher-Forced HierGen** (§2.3.2 & App. C.3: advances encoder level $l$ every $C_{\le l}$ tokens and feeds freshly encoded $X^{(l-1)}$ into $\mathcal{G}_\theta^{(l)}$, matching uncached teacher-forced forward pass bit-for-bit and diverging from RecGen after the first $C_1$ generated tokens on non-consistent weights) and (b) **Formal App. B.2 Def. B.2 Meta-Context HierGen** (decodes an entire meta-context $B = C_{\le L}$ via the same hat-fed top-down stack as RecGen, re-encoding bottom-up only at meta-context boundaries $g \to g+1$; bit-identical to RecGen across the entire first generated meta-context on a meta-aligned prompt, diverging only after the top-level update $X_{g+1}^{(L)}$). Refract adopts Eager Teacher-Forced HierGen (`.hier_gen`) as normative and explicitly separates Formal Def. B.2 Meta-Context HierGen as an optional diagnostic schedule (`.hier_gen_meta`).
   - **Consequence for Theorem B.6 at $L \ge 3$**: Against Formal Def. B.2 (`.hier_gen_meta`), bottleneck consistency $\hat{X}^{(L-1)} = X^{(L-1)}$ suffices for all $L \ge 2$ (verbatim Theorem B.6). Against normative Eager Teacher-Forced HierGen (`.hier_gen`), bottleneck consistency suffices for $L = 2$ (all published experiments), while for $L \ge 3$ exact equivalence requires consistency $\hat{X}^{(l-1)} = X^{(l-1)}$ at all latent levels $l \in \{2, \dots, L\}$.

### 4.3 D-4: Recursive Loss Eq. (1) Level $l=1$ Shape Mismatch and Reduction

- **Shape mismatch at $l=1$**: Eq. (1) writes $\sum_{l=1}^{L} \sum_{g=1}^{M_l} D(\hat{X}_{I_g^{(l)}}^{(l-1)}, X_{I_g^{(l)}}^{(l-1)})$ with $D$ as cosine distance between same-shape tensors. In all published configs (Tables 16–18), $X^{(0)} \in \mathbb{R}^{T \times (D/4)}$ (`enc_embed`) while $\hat{X}^{(0)} \in \mathbb{R}^{T \times D}$ (`dec[1]` output). Cosine similarity between $\mathbb{R}^{D/4}$ and $\mathbb{R}^{D}$ is undefined. Therefore, in `PHOTON_SPEC.md`, $\mathcal{L}_{\text{rec}}$ operates on $\mathcal{S} = \{2, \dots, L\}$ (consistent with Theorem B.6 and Figure 5a's caption referencing the encoder-side bottleneck) whenever $D_0^{\text{enc}} \neq D_0^{\text{dec}}$.
- **Sum vs. mean reduction**: Eq. (1) omits explicit $1/(M_l C_l)$ factors, while prose says *"computed for each position and averaged"*. Figure 5a/5b (p. 38379) shows initial recursive loss at iteration 0 is `~0.85–0.95` (NOT $M_2 \approx 128$), proving the published implementation averages across positions and chunks (bounded in $[0, 2]$).

### 4.4 D-5: Omission of Learned Starting Latent $\hat{X}_0^{(L)}$ from Tables 16–18

Section 2.1.2 explicitly defines a learned starting latent $\hat{X}_0^{(l)} \in \mathbb{R}^{D_l}$, yet Tables 16–18 totals (`646,399,104`, `907,162,368`, `1,229,531,520`) equal the exact sum of the printed rows with **zero** extra parameters for $\hat{X}_0^{(L)}$ (`+1,664` / `+1,792` / `+1,920`). Refract makes this explicit via `start_latent_mode: learned | zeros` (`learned` default per Section 2.1.2; `zeros` matches Table 16–18 totals to the exact integer).

---

## 5. Minor Prose & Citation Errata in P1 (D-6)

1. **Section 3.2 (p. 38371)** calls HierGen *"the standard procedure that re-encodes newly generated tokens bottom-up at every step"*. Normative Section 2.3.2 ("advances once per level-$l$ chunk") and Appendix B.2 confirm bottom-up encoding occurs at chunk/meta-context boundaries, **not** every token.
2. **Section 3.1 (p. 38371)** says *"PHOTON achieves higher TPM at both model sizes"* — carryover phrasing from P2 v1 (600M & 1.2B) despite Table 2 reporting three sizes (600M, 900M, 1.2B).
3. **Limitations (p. 38374)** says *"our largest model contains 1.2 billion parameters"* — carryover from v1/v2 despite P1 adding Appendix C.6 (2.4B model).
4. **Appendix D.1 (p. 38380)** states *"increasing $\alpha$ generally improves downstream zero-shot performance"*, contradicting Appendix C.1 Figure 4 (p. 38378), which explicitly shows non-monotonic behaviour (dropping at $\alpha=0.1, 0.2$, peaking at $\alpha=0.3$, and dropping again at $\alpha=0.4$ while PPL worsens).
5. **Appendix C.4 (p. 38379)** contains an unresolved BibTeX citation `YaRN (?)`.
6. **Appendix D.2 (p. 38380)** refers to PHOTON's stacks as *"The block decoders and token decoders in PHOTON"*, borrowing Block Transformer naming rather than Section 2's `Ctx Encoder` / `Ctx Decoder`.

---

## 6. Verification of Benchmark Tables (P1 Tables 2 & 4 vs. Mandate Section 13)

### 6.1 Seed-Value Cross-Check Against P1 Table 2 (DE Regime: 128 input / 2048 output)

| Model Size | Metric | Mandate §13 Seed | P1 Table 2 (p. 38370) | Exact Match? |
|---|---|---:|---:|---|
| 600M | Vanilla Transformer DE Throughput (K tok/s) | `1.69` | `1.69` | **EXACT** |
| 600M | Block Transformer DE Throughput (K tok/s) | `47.39` | `47.39` | **EXACT** |
| 600M | PHOTON HierGen DE Throughput (K tok/s) | `70.43` | `70.43` | **EXACT** |
| 600M | PHOTON HierGen DE Memory (GiB/sample) | `0.023` | `0.023` | **EXACT** |
| 900M | Vanilla Transformer DE Throughput (K tok/s) | `2.34` | `2.34` | **EXACT** |
| 900M | Block Transformer DE Throughput (K tok/s) | `52.67` | `52.67` | **EXACT** |
| 900M | PHOTON HierGen DE Throughput (K tok/s) | `75.52` | `75.52` | **EXACT** |
| 900M | PHOTON HierGen DE Memory (GiB/sample) | `0.027` | `0.027` | **EXACT** |
| 1.2B | Vanilla Transformer DE Throughput (K tok/s) | `1.00` | `1.00` | **EXACT** |
| 1.2B | Block Transformer DE Throughput (K tok/s) | `27.55` | `27.55` | **EXACT** |
| 1.2B | PHOTON HierGen DE Throughput (K tok/s) | `43.80` | `43.80` | **EXACT** |
| 1.2B | PHOTON HierGen DE Memory (GiB/sample) | `0.036` | `0.036` | **EXACT** |

### 6.2 RecGen Seed-Value Cross-Check Against P1 Table 4 (600M PHOTON)

| Setting | Metric | Mandate §13 Seed | P1 Table 4 (p. 38371) | Exact Match? |
|---|---|---:|---:|---|
| DE (128 in / 2048 out) | RecGen vs. HierGen Throughput (K tok/s) | `163.71` vs. `70.43` | `163.71` vs. `70.43` | **EXACT** |
| DE (128 in / 2048 out) | RecGen vs. HierGen Memory (GiB/sample) | `0.012` vs. `0.023` | `0.012` vs. `0.023` | **EXACT** |
| DE (128 in / 2048 out) | RecGen vs. HierGen TPM (K tok/s/GiB) | *(not in seed)* | `13642.50` vs. `3062.17` | Verified (`163.71 / 0.012 = 13642.50`) |
| PF (2048 in / 128 out) | RecGen vs. HierGen Throughput (K tok/s) | *(not in seed)* | `87.67` vs. `39.14` | Verified |
| PF (2048 in / 128 out) | RecGen vs. HierGen Memory (GiB/sample) | *(not in seed)* | `0.031` vs. `0.031` | Verified (equal peak prefill memory) |
| PF (2048 in / 128 out) | RecGen vs. HierGen TPM (K tok/s/GiB) | *(not in seed)* | `2828.06` vs. `1262.58` | Verified (`87.67 / 0.031 = 2828.06`) |

### 6.3 Internal Arithmetic & Headline-Number Verification

- **Throughput definition (P1 Table 9 caption, p. 38381)**: Computed over **output tokens only** (`128` output tokens in PF; `2048` output tokens in DE).
- **`TPM = Throughput / Memory`**: All 18 PF/DE entries in P1 Table 2 and all 4 entries in P1 Table 4 satisfy `Throughput / Memory` to rounding (`±0.01`). Minor rounding drift appears in Table 9 (2.4B PHOTON PF: `33.95 / 0.048 = 707.29` vs. printed `714.42`; DE: `74.42 / 0.027 = 2756.30` vs. printed `2808.20`), consistent with computing TPM from unrounded GiB values (`~0.04752` and `~0.02650` GiB) before rounding memory to 3 decimal places.
- **Headline ratio provenance**:
  - **475×** (P1 §3.1 & P3 June 2026 announcement): 1.2B PHOTON HierGen DE TPM (`1216.67`) / 1.2B Vanilla Transformer DE TPM (`2.56`) $= \mathbf{475.26\times}$ (**TPM**, NOT single-request latency speedup!).
  - **1,856× / ~$10^3\times$** (P1 Abstract & §3.2): 600M PHOTON RecGen DE TPM (`13642.50`) / 600M Vanilla Transformer DE TPM (`7.35`) $= \mathbf{1856.12\times}$ (again aggregate TPM under batch serving on DGX H200).
  - **Single-batch latency (P1 Table 8, p. 38381)**: Much smaller than TPM ratios — e.g., 600M DE `7320.83 ms` vs. Vanilla `28553.16 ms` (`3.90×` faster); 1.2B DE `9278.10 ms` vs. `42264.81 ms` (`4.56×` faster). Confirms Mandate Section 2 & 13 discipline: never equate TPM or aggregate throughput with single-request latency.
- **Zero-shot average consistency (P1 Table 2 vs. Fig. 3c/d & Table 6)**:
  - PHOTON 600M: $(35.49 + 67.70 + 42.97)/3 = \mathbf{48.72}$ (exact match to Table 6 `48.72`).
  - PHOTON 900M: $(38.24 + 69.00 + 44.32)/3 = \mathbf{50.52}$; PHOTON 1.2B: $(40.70 + 69.30 + 46.25)/3 = \mathbf{52.08}$.
