# PHOTON Engineering Specification (Refract Normative Contract)

- **Document status**: Gate G0 Normative Specification (independently authored from primary published papers)
- **Normative baseline**: P1 — Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, and Akira Sakai, *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation"*, ACL 2026 (Long Papers), pp. 38365–38383, DOI `10.18653/v1/2026.acl-long.1778`.
- **Comparative baselines referenced**: P2 (arXiv:2512.20687 v1/v2), Block Transformer (Ho et al., arXiv:2406.02657).
- **Discrepancy & ambiguity register**: See [`research/PAPER_DISCREPANCIES.md`](../research/PAPER_DISCREPANCIES.md).
- **Clean-room provenance**: Derived strictly from P1, P2, and published adjacent baselines. Zero inspection of unofficial PHOTON repositories (V1–V4) or Mote (E1).

---

## 1. Architectural Overview

PHOTON (**P**arallel **H**ierarchical **O**peration for **TO**p-down **N**etworks; P1 Section 2, Figure 1) replaces flat token-by-token global attention with a multi-level ($L \ge 1$) bottom-up / top-down autoregressive hierarchy built from four distinct operators:

1. **Context Chunker $\mathcal{C}_\theta^{(l)}$**: Aggregates $C_l$ contiguous level-$(l-1)$ states into a single level-$l$ chunk summary $A_g^{(l)}$.
2. **Context Encoder $\mathcal{F}_\theta^{(l)}$**: A global causal LLaMA-style Transformer operating over the compressed level-$l$ sequence $A_{1:M_l}^{(l)}$ to produce contextualized encoder states $X_{1:M_l}^{(l)}$.
3. **Context Converter $\mathcal{U}_\theta^{(l)}$**: A pointwise affine/1D-convolution projection expanding a single level-$l$ latent into $R_l$ level-$(l-1)$ conditioning prefix vectors $U^{(l)} \in \mathbb{R}^{R_l \times D_{l-1}^{\text{dec}}}$.
4. **Context Decoder $\mathcal{G}_\theta^{(l)}$**: A chunk-local causal LLaMA-style Transformer with bounded attention span $R_l + C_l - 1$ (independent of total sequence length $T$) that autoregressively reconstructs the $C_l$ level-$(l-1)$ outputs inside a single chunk.

At the top level ($l = L$), the coarsest contextual stream carries long-range history at rate $1 / C_{\le L}$. During inference, Refract supports independently selectable generation modes:
- **`HierGen`** (normative Refract default: **Eager Teacher-Forced HierGen**, Section 5.2; P1 Section 2.3.2 & Appendix C.3): Encoder-consistent hierarchical generation maintaining streaming encoder KV caches across levels $l = 1 \dots L$, advancing encoder level $l$ at every level-$l$ chunk boundary and feeding freshly encoded $X^{(l-1)}$ into $\mathcal{G}_\theta^{(l)}$ (bit-identical to uncached teacher-forced forward pass). Distinct from P1 Appendix B.2 Def. B.2's **Formal Meta-Context HierGen** (optional diagnostic schedule `.hier_gen_meta`, which decodes an entire meta-context $B = C_{\le L}$ through the same hat-fed top-down stack as RecGen and re-encodes bottom-up only at meta-context boundaries; see Section 5.2 & `research/PAPER_DISCREPANCIES.md` §D-3).
- **`RecGen`** (Section 2.3.3, Figure 2, Appendix B.2 Def. B.3): Recursive generation that discards encoder stacks and encoder KV caches for $l = 1 \dots L-1$ after prefill, advancing only the top-level cache $\text{KV}^{(L)}$ from decoder-side bottleneck reconstructions $\hat{X}^{(L-1)}$.

---

## 2. Formal Notation, Index Conventions, and Shifting

### 2.1 Paper 1-Based vs. Refract 0-Based Index Mapping

P1 (Table 1, Section 2.1, Appendix A.1) uses 1-based indexing; Refract implementations (Zig/Metal) use 0-based indexing. All downstream code MUST adhere to the exact bijection below:

| Quantity | P1 Math (1-based) | Refract Index (0-based) | Definition / Domain |
|---|---|---|---|
| Hierarchy depth | $L \in \mathbb{N}_{\ge 1}$ | `num_levels: usize` | $L \ge 1$ ($L=2$ in published configs) |
| Level index | $l \in [L] = \{1, \dots, L\}$ | `lvl = l - 1` $\in [0, L)$ | $l=1$ is finest (token-adjacent); $l=L$ is coarsest (top) |
| Chunk length at level $l$ | $C_l \in \mathbb{N}_{\ge 1}$ | `chunk_sizes[l - 1]` | Units of level $(l-1)$ per level-$l$ chunk |
| Cumulative compression | $C_{\le l} := \prod_{k=1}^{l} C_k$, $C_{\le 0} := 1$ | `cum_stride[l]` | Tokens per level-$l$ unit; meta-context size $B := C_{\le L}$ |
| Token sequence length | $T$ | `seq_len: usize` | Training/divisible case: $B \mid T$; runtime: arbitrary $T \ge 0$ |
| Units at level $l$ | $M_0 := T$, $M_l := M_{l-1} / C_l = T / C_{\le l}$ | `M[l]` | For arbitrary runtime $T$: complete units $M_l^{\text{full}} = \lfloor T / C_{\le l} \rfloor$ |
| Chunk index at level $l$ | $g \in [M_l] = \{1, \dots, M_l\}$ | `g0 = g - 1` $\in [0, M_l)$ | Contiguous partition of level $(l-1)$ |
| Intra-chunk position | $j \in [C_l] = \{1, \dots, C_l\}$ | `j0 = j - 1` $\in [0, C_l)$ | Local step within chunk $g$ |
| Level-$l$ chunk index set | $I_g^{(l)} := \{(g-1)C_l + i \mid i \in [C_l]\}$ | `[g0 * C_l .. (g0 + 1) * C_l)` | Partition of $[M_{l-1}]$ (Appendix A.1) |
| Meta-context token set | $J_g := \{(g-1)B + 1, \dots, gB\}$, $g \in [G]$ | `[g0 * B .. (g0 + 1) * B)` | $G = M_L = T / B$ (Appendix A.1) |
| Converter prefix length | $R_l \in \mathbb{N}_{\ge 1}$ | `prefix_lens[l - 1]` | Conditioning vectors emitted by $\mathcal{U}_\theta^{(l)}$ ($R_l = 2$ in Tables 16–18) |

### 2.2 Non-Conflation of State Streams

Implementations MUST represent the five intermediate streams with distinct named types/buffers and NEVER alias or conflate them:

| Stream | Symbol | Producer | Shape (Divisible $T$) | Semantic Role |
|---|---|---|---|---|
| **Encoder token inputs** | $X^{(0)}$ | `enc_embed(t)` | `[T, D_0_enc]` | Raw encoder-side token embeddings ($D_0^{\text{enc}} = D_1 / C_1$ for concat chunker) |
| **Aggregated chunk summaries** | $A^{(l)}$ | $\mathcal{C}_\theta^{(l)}(X^{(l-1)})$ | `[M_l, D_l]` | Uncontextualized chunk features fed **into** $\mathcal{F}_\theta^{(l)}$ |
| **Contextual encoder states** | $X^{(l)}$ | $\mathcal{F}_\theta^{(l)}(A^{(l)})$ | `[M_l, D_l]` | Causally contextualized bottom-up latents **out of** $\mathcal{F}_\theta^{(l)}$ (and $\mathcal{L}_{\text{rec}}$ targets) |
| **Converter conditioning prefixes** | $U^{(l)}$ | $\mathcal{U}_\theta^{(l)}(\cdot)$ | `[M_l, R_l, D_{l-1_dec}]` | Expanded conditioning prefix vectors prepended to local decoder $\mathcal{G}_\theta^{(l)}$ |
| **Top-down decoder reconstructions** | $\hat{X}^{(l-1)}$ | $\mathcal{G}_\theta^{(l)}(U^{(l)}, \cdot)$ | `[M_{l-1}, D_{l-1_dec}]` | Local decoder outputs; $\hat{X}^{(0)}$ projects via `lm_head` to vocab logits; $\hat{X}^{(L-1)}$ feeds $\mathcal{C}_\theta^{(L)}$ in RecGen |

Additional distinct stream:
- **Decoder token inputs**: $E_{\text{dec}}(t) = \text{dec\_embed}(t) \in \mathbb{R}^{T \times D_0^{\text{dec}}}$, used solely as autoregressive local token inputs to $\mathcal{G}_\theta^{(1)}$. It is **untied** from $X^{(0)}$ (`enc_embed`) and `lm_head`.

### 2.3 Causal Shifting Convention and Tree Alignment (Normative Resolution)

To guarantee strict token-level causality with zero future leakage AND zero intra-meta-context blind spots (reconciling P1 Section 2.1.2 with Figures 1–2, Appendix B.2, and Tables 2 & 6; see `research/PAPER_DISCREPANCIES.md` §D-3):

1. **Single Causal Shift at Top Level ($l = L$)**:
   - Introduce a single top-level starting latent $X_0^{(L)} \in \mathbb{R}^{D_L}$ (`start_latent_mode = learned` by default per P1 Section 2.1.2; `zeros` optional for exact Table 16–18 scalar parity).
   - For meta-context $g \in [M_L]$ (0-based `g0 = 0 .. M_L - 1`), the conditioning latent entering $\mathcal{U}_\theta^{(L)}$ is:
     $$Z_{g-1}^{(L)} := \begin{cases} X_0^{(L)} & \text{if } g = 1 \text{ (`g0 == 0`)}, \\ X_{g-1}^{(L)} & \text{if } g \ge 2 \text{ (`g0 >= 1`)}. \end{cases}$$
   - $U_{g-1}^{(L)} := \mathcal{U}_\theta^{(L)}(Z_{g-1}^{(L)}) \in \mathbb{R}^{R_L \times D_{L-1}}$. Note that $X_{M_L}^{(L)}$ is NOT consumed to predict tokens within $t_{1:T}$; during generation it conditions the next meta-context $M_L + 1$.
2. **Tree-Aligned Direct Expansion at Lower Decoder Levels ($l = L-1, \dots, 1$)**:
   - At each level $l \in \{L, \dots, 2\}$, decoding chunk $g \in [M_l]$ produces $C_l$ reconstructed level-$(l-1)$ states $\hat{X}_{I_g^{(l)}}^{(l-1)} = [\hat{X}_{(g-1)C_l + 1}^{(l-1)}, \dots, \hat{X}_{g C_l}^{(l-1)}]$.
   - Each $\hat{X}_k^{(l-1)}$ (for $k \in [M_{l-1}]$) directly conditions the level-$(l-1)$ converter for chunk $k$ **without a second shift**:
     $$U_k^{(l-1)} := \mathcal{U}_\theta^{(l-1)}(\hat{X}_k^{(l-1)}) \in \mathbb{R}^{R_{l-1} \times D_{l-2}^{\text{dec}}}.$$
   - Because $X_{g-1}^{(L)}$ encodes strictly tokens $t_{1:(g-1)B}$, and every step $j \in [C_l]$ of $\mathcal{G}_\theta^{(l)}$ only sees $U^{(l)}$ plus strictly earlier sub-chunks $<j$, **every reconstructed state $\hat{X}_k^{(l-1)}$ depends strictly on tokens preceding chunk $I_k^{(l-1)}$**.
3. **Target-Aligned Token Output Convention (Convention P)**:
   - For each level-1 chunk $k \in [M_1]$ spanning target tokens $I_k^{(1)} = \{t_{(k-1)C_1+1}, \dots, t_{k C_1}\}$:
     - The input sequence to $\mathcal{G}_\theta^{(1)}$ has length $R_1 + C_1 - 1$:
       $$S_k^{(1)} := \left[\; U_k^{(1)}[0], \dots, U_k^{(1)}[R_1 - 1],\; E_{\text{dec}}(t_{(k-1)C_1+1}), \dots, E_{\text{dec}}(t_{k C_1 - 1}) \;\right] \in \mathbb{R}^{(R_1 + C_1 - 1) \times D_0^{\text{dec}}}.$$
     - Discard the first $R_1 - 1$ output positions (redundant prefix positions, matching Block Transformer `BaseTokenDecoder` prefix adaptation).
     - The remaining $C_1$ output hidden states at indices $[R_1 - 1, \dots, R_1 + C_1 - 2]$ form $\hat{X}_{I_k^{(1)}}^{(0)} \in \mathbb{R}^{C_1 \times D_0^{\text{dec}}}$:
       - Local output $j_0 = 0$ (from position $R_1 - 1$, attending to $U_k^{(1)}[0..R_1-1]$) $\xrightarrow{\text{lm\_head}}$ predicts **$t_{(k-1)C_1 + 1}$** given $t_{1:(k-1)C_1}$.
       - Local output $j_0 \in \{1, \dots, C_1 - 1\}$ (from position $R_1 - 1 + j_0$, attending to $U_k^{(1)}[0..R_1-1]$ and $E_{\text{dec}}(t_{(k-1)C_1 + 1 .. (k-1)C_1 + j_0})$) $\xrightarrow{\text{lm\_head}}$ predicts **$t_{(k-1)C_1 + j_0 + 1}$** given $t_{1:(k-1)C_1 + j_0}$.
   - **Global logit indexing**: `logits[p]` (0-based, $p \in [0, T)$) is the next-token distribution predicting token `t[p]` given strict prefix `t[0..p-1]`.
     - At `p = 0`: `logits[0]` depends solely on $X_0^{(L)}$ (zero prior tokens).
     - For next-token NLL (P1 Section 2.2: $\mathcal{L}_{\text{token}} = -\sum_{i=1}^{T-1} \log p_\theta(t_{i+1} \mid t_{1:i})$): supervise `logits[1..T-1]` against `t[1..T-1]` (excluding `p = 0` when unprefixed, or masking `p = 0` when `t[0] = BOS`). Both yield the exact same $T-1$ conditional log-probabilities.

### 2.4 Causal Masks (P1 Appendix A.1)

1. **Global Context Encoder Mask $\mathcal{M}_{\text{enc}}^{(l)} \in \{0, -\infty\}^{M_l \times M_l}$**:
   Standard lower-triangular causal mask over level-$l$ chunks:
   $$\mathcal{M}_{\text{enc}}^{(l)}[q, k] = \begin{cases} 0 & \text{if } k \le q, \\ -\infty & \text{if } k > q. \end{cases}$$
2. **Local Context Decoder Mask $\mathcal{M}_{R_l, C_l}^{(l-1)} \in \{0, -\infty\}^{(R_l + C_l - 1) \times (R_l + C_l - 1)}$** (P1 Appendix A.1):
   Standard lower-triangular causal mask applied independently to each chunk's local sequence of length $W_l := R_l + C_l - 1$:
   $$\mathcal{M}_{R_l, C_l}^{(l-1)}[q, k] = \begin{cases} 0 & \text{if } k \le q, \\ -\infty & \text{if } k > q. \end{cases}$$
   - For output step $j \in [C_l]$ (sequence query position $q = R_l + j - 2$ in 0-based): attends strictly to the $R_l$ converter prefix vectors (`0 .. R_l - 1`) and the $j - 1$ preceding intra-chunk positions (`R_l .. R_l + j - 2`).
   - **Hard isolation invariant**: There is **zero** cross-chunk attention at level $l - 1$ inside $\mathcal{G}_\theta^{(l)}$. Maximum attention span is $W_l = R_l + C_l - 1$, independent of $T$.
   - For incremental single-step decoding at local step $j \in [C_l]$: prefix prefill runs $q \in [0, R_l)$ (cache length becomes $R_l$, emitting output $j=1$); each subsequent step $j \ge 2$ feeds 1 vector at position $R_l + j - 2$ attending to all $R_l + j - 1$ cached local KVs.

### 2.5 Causality Proof Sketch (End-to-End Dependency Bound)

For any token index $p \in [0, T)$ (0-based), let $k_l(p) := \lfloor p / C_{\le l} \rfloor$ be the 0-based chunk index at level $l$.
- $X_{g_0}^{(l)}$ depends strictly on tokens $[0, (g_0 + 1) C_{\le l})$.
- At top level $L$, decoding meta-context $g_0 = k_L(p)$ uses $X_{g_0 - 1}^{(L)}$, which depends strictly on tokens $[0, g_0 B)$ (empty if $g_0 = 0$).
- Inductively descending $l = L \to 1$:
  - Under **teacher-forced / HierGen** (T1): local step $j_0 = k_{l-1}(p) \bmod C_l$ of $\mathcal{G}_\theta^{(l)}$ sees $U^{(l)}$ (tokens $< g_0 C_{\le l}$) plus strictly preceding encoder states $X_{g_0 C_l + m}^{(l-1)}$ for $0 \le m < j_0$ (tokens $< (g_0 C_l + j_0) C_{\le l-1} = k_{l-1}(p) C_{\le l-1}$).
  - Under **RecGen**: local step $j_0$ sees $U^{(l)}$ plus strictly preceding reconstructions $\hat{X}^{(l-1)}$ (which depend strictly on tokens $< g_0 B \le k_{l-1}(p) C_{\le l-1}$).
- At $l = 1$: local step $p \bmod C_1$ sees $U_{k_1(p)}^{(1)}$ (tokens $< k_1(p) C_1$) plus local tokens $[k_1(p) C_1, p)$.
- **Conclusion**: `logits[p]` depends strictly on `t[0 .. p-1]`. Perturbing any token `t[q]` with $q \ge p$ MUST produce zero change in `logits[p]` (within exact FP32 determinism / stated tolerance).

---

## 3. Module Specifications and Tensor Contracts

### 3.1 Backbone Transformer Stack (LLaMA Architecture; P1 Section 3, Appendix D.2)

Every `Ctx Encoder` ($\mathcal{F}_\theta^{(l)}$) and `Ctx Decoder` ($\mathcal{G}_\theta^{(l)}$) is an $N$-layer pre-norm LLaMA causal Transformer stack followed by a **per-stack final RMSNorm** (verified to exact integer counts across P1 Tables 10–18):

- **Layer input/output**: $h \in \mathbb{R}^{S \times D}$ (row-major `[seq, hidden]`).
- **RMSNorm**:
  $$\text{RMSNorm}(x; \gamma) = \frac{x}{\sqrt{\frac{1}{D}\sum_{d=0}^{D-1} x_d^2 + \epsilon}} \odot \gamma, \qquad \gamma \in \mathbb{R}^{D}.$$
  `rms_norm_eps` is an explicit manifest parameter (default `1e-5` per LLaMA-1/2; configurable e.g. `1e-6`).
- **Attention sublayer** (no bias on $W_q, W_k, W_v, W_o$):
  - Parameters:
    - `w_q: [n_heads * head_dim, D]` (with `n_heads * head_dim == D` in published configs)
    - `w_k: [n_kv_heads * head_dim, D]`
    - `w_v: [n_kv_heads * head_dim, D]`
    - `w_o: [D, n_heads * head_dim]`
  - Constraint: `head_dim % 2 == 0`, `n_heads % n_kv_heads == 0` (MHA when `n_kv_heads == n_heads`; GQA supported generically).
  - **Positional Encoding (RoPE)**:
    - Applied to $Q$ and $K$ per head using `rope_theta` (default `10000.0`, explicit in manifest).
    - **Encoder stacks $\mathcal{F}_\theta^{(l)}$**: Global chunk positions `pos = 0, 1, ..., M_l - 1`. Optional **YaRN** context-extension scaling (P1 Appendix C.4) is applied **exclusively** to encoder stacks $\mathcal{F}_\theta^{(1 \dots L)}$.
    - **Decoder stacks $\mathcal{G}_\theta^{(l)}$**: Local intra-chunk positions `pos = 0, 1, ..., R_l + C_l - 2` (ALWAYS reset to `0` at every chunk boundary; NEVER YaRN-scaled).
  - Scaled dot-product attention with scale $1 / \sqrt{\text{head\_dim}}$ and causal mask $\mathcal{M}$.
  - Residual add: $h' = h + \text{Attn}(\text{RMSNorm}(h; \gamma_{\text{attn}}))$.
- **SwiGLU FFN sublayer** (no bias on $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$):
  - Parameters: `w_gate: [d_ff, D]`, `w_up: [d_ff, D]`, `w_down: [D, d_ff]`.
  - Computation: $\text{FFN}(u) = W_{\text{down}}\!\left(\text{SiLU}(W_{\text{gate}} u) \odot (W_{\text{up}} u)\right)$, where $\text{SiLU}(z) = z \cdot \sigma(z)$.
  - Residual add: $h_{\text{out}} = h' + \text{FFN}(\text{RMSNorm}(h'; \gamma_{\text{ffn}}))$.
- **Final stack norm**: $y = \text{RMSNorm}(h^{(N)}; \gamma_{\text{final}})$, $\gamma_{\text{final}} \in \mathbb{R}^{D}$.
- **Exact parameter count of an $N$-layer stack**:
  $$P_{\text{stack}}(D, d_{\text{ff}}, n_h, n_{kv}, d_h, N) = N \cdot \Big( 2 D (n_h d_h) + 2 D (n_{kv} d_h) + 3 D d_{\text{ff}} + 2 D \Big) + D.$$
  When $n_h d_h = n_{kv} d_h = D$:
  $$P_{\text{stack}}(D, d_{\text{ff}}, N) = N \cdot (4 D^2 + 3 D d_{\text{ff}} + 2 D) + D.$$

### 3.2 Embeddings and Output Head

| Module | Weight Tensor | Shape | Bias | Tied? |
|---|---|---|---|---|
| Encoder Token Embedder | `enc_embed.weight` | `[V, D_0_enc]` | None | Untied |
| Decoder Token Embedder | `dec_embed.weight` | `[V, D_0_dec]` | None | Untied |
| LM Output Head | `lm_head.weight` | `[V, D_0_dec]` | None | Untied |

- **Dimension validation rule for `D_0_enc`**: `D_0_enc` is **NOT** subject to `n_heads` or even-`head_dim` divisibility checks because no self-attention or RoPE runs at level 0 (e.g., published 600M has `416 / 32 = 13` and 1.2B has `480 / 32 = 15`, both odd, while `D_1 = C_1 * D_0_enc` satisfies even `head_dim = 52, 60`). Only `D_1 = C_1 * D_0_enc` (when `chunker_type[0] == concat`) and stack hidden dimensions `D_l` ($l \ge 1$) / `D_0_dec` are validated against `n_heads * head_dim` and `head_dim % 2 == 0`.

### 3.3 Context Chunker $\mathcal{C}_\theta^{(l)}$

Maps a contiguous chunk $X_{I_g^{(l)}}^{(l-1)} \in \mathbb{R}^{C_l \times D_{l-1}}$ into $A_g^{(l)} \in \mathbb{R}^{D_l}$:

| `chunker_type` | Level Use (Tables 16–18) | Forward Operation | Tensors & Shapes | Exact Param Count |
|---|---|---|---|---|
| `concat` | Level $l = 1$ (requires $D_l = C_l D_{l-1}$) | Flatten `[C_l, D_{l-1}] -> [C_l * D_{l-1}]` | None | `0` |
| `rmsnorm_linear` *(normative default for $l \ge 2$)* | Level $l \ge 2$ | $z = \text{flatten}(X_{I_g^{(l)}}^{(l-1)}) \in \mathbb{R}^{C_l D_{l-1}}$; $A_g^{(l)} = W \cdot \text{RMSNorm}(z; \gamma) + b$ | `norm.weight: [C_l * D_{l-1}]`, `proj.weight: [D_l, C_l * D_{l-1}]`, `proj.bias: [D_l]` | $C_l D_{l-1} D_l + C_l D_{l-1} + D_l$ (= $4D^2 + 5D$ when $C_l=4, D_{l-1}=D_l=D$) |
| `pos_linear` *(variant)* | Alternative matching exact Table 16–18 count | Add `pos_emb: [C_l, D_{l-1}]`, flatten, apply `Linear(C_l*D_{l-1} -> D_l, bias=True)` | `pos_emb: [C_l, D_{l-1}]`, `proj.weight: [D_l, C_l * D_{l-1}]`, `proj.bias: [D_l]` | $C_l D_{l-1} D_l + C_l D_{l-1} + D_l$ |
| `linear` *(minimal)* | Optional tiny/custom models | Flatten + `Linear(C_l*D_{l-1} -> D_l, bias=True)` | `proj.weight: [D_l, C_l * D_{l-1}]`, `proj.bias: [D_l]` | $C_l D_{l-1} D_l + D_l$ |

> **Provenance note**: P1 Tables 16–18 list `Ctx Chunker (block=4, linear)` parameter counts `11,083,904` ($D=1664$), `12,854,016` ($D=1792$), and `14,755,200` ($D=1920$), which satisfy $4D^2 + 5D$ identically across all three scales rather than bare linear $4D^2 + D$. See `research/PAPER_DISCREPANCIES.md` §D-2 for the exact analysis.

### 3.4 Context Converter $\mathcal{U}_\theta^{(l)}$

P1 Section 2.1.2 states that $\mathcal{U}_\theta^{(l)}$ is a 1D convolution expanding a single vector $z \in \mathbb{R}^{D_l}$ into $R_l$ conditioning vectors $U \in \mathbb{R}^{R_l \times D_{l-1}^{\text{dec}}}$. Cross-verification against P1 Tables 13–18 and Block Transformer's `BaseTokenDecoder.expansion_layer` (`nn.Conv1d(in_channels=D_l, out_channels=R_l * D_{l-1}^{dec}, kernel_size=1, stride=1, padding=0, bias=True)`) confirms:

- **Mathematical equivalence**: A `kernel_size=1, stride=1, padding=0` 1D convolution over a length-1 sequence is **mathematically identical** to an affine projection followed by reshape:
  $$y = W_{\text{conv}} z + b_{\text{conv}} \in \mathbb{R}^{R_l D_{l-1}^{\text{dec}}}, \qquad U = \text{reshape}(y, [R_l, D_{l-1}^{\text{dec}}]).$$
- **Tensors**:
  - `weight`: `[R_l * D_{l-1_dec}, D_l]` (row-major; reshape axis ordering: prefix index `r` is the **outer** axis `[R_l, D_{l-1_dec}]`, so `U[r, d] = y[r * D_{l-1_dec} + d]`).
  - `bias`: `[R_l * D_{l-1_dec}]`.
- **Exact parameter count**:
  $$P_{\text{conv}}(D_l, D_{l-1}^{\text{dec}}, R_l) = R_l D_l D_{l-1}^{\text{dec}} + R_l D_{l-1}^{\text{dec}}.$$
  For $R_l = 2, D_l = D_{l-1}^{\text{dec}} = D$: $2 D^2 + 2 D$ (`5,541,120` for 600M; `6,426,112` for 900M; `7,376,640` for 1.2B — exact match to all six converter rows across P1 Tables 13–18).

### 3.5 Top-Level Starting Latent $X_0^{(L)}$

- **Tensor**: `start_latent: [D_L]` when `start_latent_mode == learned` (default, per P1 Section 2.1.2). MUST be initialized to non-zero values (e.g., $\mathcal{N}(0, 0.02^2)$) during training to avoid RMSNorm backward singularities on an identically zero input vector.
- When `start_latent_mode == zeros`, treated as a constant zero vector of shape `[D_L]` (0 trainable parameters, matching the exact row sum of Tables 16–18; see `research/PAPER_DISCREPANCIES.md` §D-5). **Inference/parameter-parity only** — do not use for training with pre-norm RMSNorm.

### 3.6 Precision / Dtype Contract

- **Gate G1 Reference CPU Oracle**: Strict **FP32** (`f32`) for all weights, activations, norms, RoPE, softmax, KV caches, and losses.
- **Production Metal Engine (G4+)**:
  - Weights: `f32`, `f16`, or `bf16` (quantized formats deferred to G6 after precision error analysis).
  - Accumulators (RMSNorm variance, attention softmax log-sum-exp, cosine similarity dot/norms, cross-entropy NLL): MUST accumulate in **FP32** regardless of activation storage dtype.
  - KV caches: explicit per-session dtype (`f32` / `f16` / `bf16`); logical byte accounting MUST derive directly from `layers * 2 * seq_len * n_kv_heads * head_dim * sizeof(kv_dtype)`.

---

## 4. Training Forward Pass vs. Runtime Scheduling & Parallelism

### 4.1 Teacher-Forced Training Forward Pass (Divisible Sequence $B \mid T$)

Given input tokens $t_{0:T-1}$ (0-based, length $T$ divisible by $B = C_{\le L}$):

1. **Bottom-Up Encoding** ($l = 1 \to L$, sequential across levels; fully parallel across positions within each level):
   - $X^{(0)} = \text{enc\_embed}(t_{0:T-1}) \in \mathbb{R}^{T \times D_0^{\text{enc}}}$.
   - For $l = 1 \dots L$:
     - Partition $X^{(l-1)}$ into $M_l = M_{l-1} / C_l$ chunks of shape `[M_l, C_l, D_{l-1}]`.
     - $A^{(l)} = \mathcal{C}_\theta^{(l)}(X^{(l-1)}) \in \mathbb{R}^{M_l \times D_l}$ (parallel across all $M_l$ chunks).
     - $X^{(l)} = \mathcal{F}_\theta^{(l)}(A^{(l)}) \in \mathbb{R}^{M_l \times D_l}$ (global causal attention over length $M_l$).
2. **Top-Level Shift**:
   - Form $Z^{(L)} \in \mathbb{R}^{M_L \times D_L}$ in 0-based indexing: `Z^(L)[0] = start_latent` ($\hat{X}_0^{(L)}$) and `Z^(L)[g0] = X^(L)[g0 - 1]` for `g0 = 1 .. M_L - 1`.
3. **Top-Down Teacher-Forced Decoding** ($l = L \to 1$, sequential across levels; **100% parallel across all $M_l$ chunks and all $W_l$ local positions** within each level):
   - For $l = L \dots 1$:
     - Conditioning input latent for chunk `g0` $\in [0, M_l)$:
       - If $l = L$: $Z^{(L)}[g_0]$.
       - If $l < L$: $\hat{X}^{(l)}[g_0]$ (from the decoder one level above).
     - $U^{(l)} = \mathcal{U}_\theta^{(l)}(\text{cond}) \in \mathbb{R}^{M_l \times R_l \times D_{l-1}^{\text{dec}}}$.
     - Teacher-forced intra-chunk history (`<j` inputs, length $C_l - 1$ per chunk):
       - If $l \ge 2$: `hist[g0] = X^(l-1)[g0 * C_l .. g0 * C_l + C_l - 2]` (encoder contextual states!).
       - If $l = 1$: `hist[g0] = dec_embed(t[g0 * C_1 .. g0 * C_1 + C_1 - 2])` (decoder token embeddings!).
     - Concatenate `S[g0] = concat(U^(l)[g0], hist[g0])` $\in \mathbb{R}^{(R_l + C_l - 1) \times D_{l-1}^{\text{dec}}}$ across batch `[M_l, R_l + C_l - 1, D_{l-1_dec}]`.
     - Apply $\mathcal{G}_\theta^{(l)}$ with local causal mask $\mathcal{M}_{R_l, C_l}^{(l-1)}$ and local RoPE positions `0 .. R_l + C_l - 2`.
     - Slice output positions `[R_l - 1 .. R_l + C_l - 2]` and reshape `[M_l, C_l, D_{l-1_dec}] -> [M_{l-1}, D_{l-1_dec}]` to form $\hat{X}^{(l-1)}$.
4. **Logits**:
   - `logits = lm_head(X_hat^(0))` $\in \mathbb{R}^{T \times V}$.
5. **Extension to Arbitrary Non-Divisible Length $T \ge 0$ (Uncached Reference Forward)**:
   - For $T = 0$: return empty `logits` `[0, V]`.
   - For arbitrary $T > 0$ (not necessarily divisible by $B$):
     - **Full-chunks-only encoding**: At each level $l = 1 \dots L$, encode **only** the $q_l = \lfloor T / C_{\le l} \rfloor$ complete chunks (zero fabricated padding!). Trailing incomplete units remain unencoded at level $l$.
     - **Top-down decoding of complete + open trailing chunks**: Let $N_l := \lceil T / C_{\le l} \rceil$ be the number of level-$l$ chunks covering tokens `[0..T-1]` (so $N_l = q_l$ if $C_{\le l} \mid T$, else $q_l + 1$). At level $l = L \dots 1$:
       - Complete chunks `g0 = 0 .. q_l - 1` decode all $C_l$ outputs from `[U^(l)[g0]; hist_complete]` (length $R_l + C_l - 1$).
       - If $N_l > q_l$, the single trailing open chunk `g0 = q_l` needs $m_l := N_{l-1} - q_l C_l \in [1, C_l]$ outputs (where $N_0 := T$); feed `[U^(l)[q_l]; hist_partial]` of length $R_l + m_l - 1$ (using the $m_l - 1$ preceding complete level-$(l-1)$ encoder states for $l \ge 2$, or the $m_1 - 1$ trailing token embeddings for $l = 1$) and slice the last $m_l$ outputs `[R_l - 1 .. R_l + m_l - 2]`.
     - Produces `logits[0..T-1]` under Convention P with zero padding bias and bit-exact equivalence to cached `HierGen` prefill/rollout.

### 4.2 Legal Parallelism Matrix

| Execution Phase | Dependencies | Legally Parallelizable Work | Forbidden Parallelism |
|---|---|---|---|
| **Training (Teacher-Forced)** | $E^{(1)} \to \dots \to E^{(L)} \to D^{(L)} \to \dots \to D^{(1)}$ | Within each $E^{(l)}$: all $M_l$ chunkers & batch. Within each $D^{(l)}$: **all $M_l$ chunks AND all $W_l$ local positions in parallel**. | Skipping level order $D^{(l+1)} \to D^{(l)}$. |
| **Prefill (Prompt $T_p$)** | Same bottom-up $E^{(1)} \to \dots \to E^{(L)}$ on complete prompt chunks; then open-chunk local decode setup | All complete chunks at level $l$ run in a single parallel causal prefill pass through $\mathcal{F}_\theta^{(l)}$. Note: completed prompt chunks do NOT need decoder execution during prefill unless prompt logprobs are requested! | Running decoder on closed historical prompt chunks unnecessarily (wasted compute). |
| **HierGen Decode (Single Request)** | At chunk boundary $k$: $D^{(1)}[k]$ finishes $C_1$ tokens $\to E^{(1)}$ step $k \to$ (if $C_2$ boundary: $E^{(2)}$ step) $\to D^{(2)}$ next step $\to D^{(1)}[k+1]$ | Across concurrent requests/batch; across attention heads and matmul tiles. | Running $D^{(1)}[k+1]$ before $E^{(1)}[k]$ finishes (violates T1 encoder-consistent dependency). |
| **RecGen Decode (Single Request)** | For meta-context $g$: $D^{(L)}$ runs $C_L$ sequential latent steps $\to \hat{X}_{I_g^{(L)}}^{(L-1)}$; then lower levels $D^{(L-1)} \to \dots \to D^{(1)}$ expand tree | **1. All $C_L$ child subtrees (all $B / C_1$ level-1 chunks) decode IN PARALLEL** across chunks in $D^{(L-1 \dots 1)}$!<br>**2. Top-level encoder step $\text{STEP}_{\mathcal{F}_\theta^{(L)}}(\mathcal{C}_\theta^{(L)}(\hat{X}_{I_g^{(L)}}^{(L-1)}), \text{KV}_{\le g-1}^{(L)})$ is 100% independent of $D^{(L-1 \dots 1)}$ and MAY legally overlap in parallel with token decoding of $t_{J_g}$!** | Advancing $D^{(L)}$ for meta-context $g+1$ before $\text{STEP}_{\mathcal{F}_\theta^{(L)}}$ completes; committing tokens after an earlier chunk's EOS. |

---

## 5. Generation Modes: `HierGen` and `RecGen`

Both modes MUST be independently selectable (`mode = .hier_gen | .rec_gen`; optional diagnostic `.hier_gen_meta` for P1 Appendix B.2 Def. B.2) on the same checkpoint.

### 5.1 Shared Hierarchical Prefill (Arbitrary Prompt Length $T_p \ge 0$)

Let $T_p \ge 0$ be the prompt token length. Define at each level $l \in [L]$:
- Complete chunks at level $l$: $q_l := \lfloor T_p / C_{\le l} \rfloor$ (with $q_0 := T_p$).
- Completed sub-chunks inside the currently open level-$l$ chunk: $r_l := q_{l-1} \bmod C_l \in [0, C_l)$.

**Prefill algorithm**:
1. **Bottom-Up Encoder Prefill ($l = 1 \dots L$)**:
   - If $q_1 > 0$: embed tokens $t_{0 : q_1 C_1 - 1}$ via `enc_embed`, chunk into $q_1$ summaries $A^{(1)}[0..q_1-1]$, run causal prefill through $\mathcal{F}_\theta^{(1)}$ to obtain $X^{(1)}[0..q_1-1]$ and populate $\text{KV}^{(1)}$ (length $q_1$).
   - For $l = 2 \dots L$: if $q_l > 0$, chunk $X^{(l-1)}[0..q_l C_l - 1]$ via $\mathcal{C}_\theta^{(l)}$ into $A^{(l)}[0..q_l-1]$, run causal prefill through $\mathcal{F}_\theta^{(l)}$ to obtain $X^{(l)}[0..q_l-1]$ and populate $\text{KV}^{(l)}$ (length $q_l$).
   - Save open trailing partial buffers:
     - Token buffer `pending_tokens`: $t_{q_1 C_1 .. T_p - 1}$ (length $r_1 = T_p \bmod C_1$).
     - For each $l \in \{2, \dots, L\}$: open level-$(l-1)$ state buffer `open_enc_states[l]`: $X^{(l-1)}[q_l C_l .. q_{l-1} - 1]$ (length $r_l = q_{l-1} \bmod C_l$).
2. **Open-Chunk Top-Down Decoder State Initialization ($l = L \to 1$)**:
   - At $l = L$: conditioning latent is `X_top = (q_L == 0) ? start_latent : X^(L)[q_L - 1]`.
   - For $l = L \dots 2$:
     - Compute $U^{(l)} = \mathcal{U}_\theta^{(l)}(\text{cond}) \in \mathbb{R}^{R_l \times D_{l-1}}$.
     - Prefill local decoder $\mathcal{G}_\theta^{(l)}$ on `[U^(l); open_enc_states[l]]` (length $R_l + r_l$), storing local KV cache `local_kv[l]` (length $R_l + r_l$).
     - Take the last output vector (at position $R_l + r_l - 1$) as the active conditioning latent `cond` $= \hat{X}_{q_{l-1}}^{(l-1)}$ for level $l-1$!
   - At $l = 1$:
     - Compute $U^{(1)} = \mathcal{U}_\theta^{(1)}(\text{cond}) \in \mathbb{R}^{R_1 \times D_0^{\text{dec}}}$.
     - Prefill local decoder $\mathcal{G}_\theta^{(1)}$ on `[U^(1); dec_embed(pending_tokens)]` (length $R_1 + r_1$), storing local KV cache `local_kv[1]` (length $R_1 + r_1$).
     - The last output vector (at position $R_1 + r_1 - 1$) projected through `lm_head` produces `next_logits` predicting token $t_{T_p}$!
3. **Mode-Specific Post-Prefill Transition**:
   - **`HierGen`**: Retain all encoder stacks $\mathcal{F}_\theta^{(1 \dots L)}$, all encoder KV caches $\text{KV}^{(1 \dots L)}$, and all `open_enc_states`.
   - **`RecGen`**:
     - **Precondition check**: Require $L \ge 2$ (or $L = 1$ with $D_0^{\text{enc}} == D_0^{\text{dec}}$). If $L = 1$ and $D_0^{\text{enc}} \neq D_0^{\text{dec}}$, return explicit error `RecGenUnsupportedForDimMismatch`.
     - **Discard encoder-side KV caches $\text{KV}^{(1 \dots L-1)}$ immediately!**
     - Retain ONLY:
       - Top-level encoder KV cache $\text{KV}^{(L)}$ (length $q_L$),
       - Top-level chunker $\mathcal{C}_\theta^{(L)}$ and top-level encoder $\mathcal{F}_\theta^{(L)}$ weights,
       - All decoder stacks $\mathcal{D}_\theta^{(1 \dots L)}$ and their bounded local KV caches `local_kv[1..L]`,
       - `open_bottleneck[0 .. r_L - 1]`: ONLY the $r_L < C_L$ already-completed prompt encoder bottleneck vectors `open_enc_states[L][0 .. r_L - 1]` (capacity $C_L$; empty if $B \mid T_p$). Intermediate encoder buffers `open_enc_states[2..L-1]` are **discarded** because $\mathcal{C}_\theta^{(1..L-1)}$ and $\mathcal{F}_\theta^{(1..L-1)}$ are no longer invoked.
       - `active_rec_state[l]` ($l \in \{1, \dots, L-1\}$, one vector of dim $D_l$ per level): the currently open chunk's top-down reconstruction $\hat{X}_{q_l}^{(l)}$ just emitted by $\mathcal{G}_\theta^{(l+1)}$ during Step 2 (NOT yet appended to `open_bottleneck` until its level-$(L-1)$ chunk completes!).
     - **Release encoder residency** for `enc_embed`, $\mathcal{C}_\theta^{(1 \dots L-1)}$, and $\mathcal{F}_\theta^{(1 \dots L-1)}$ whenever no active HierGen/prefill sessions require them (see Section 6.5).

### 5.2 `HierGen` Exact Decode Schedule (Normative Eager Teacher-Forced vs. Formal Def. B.2)

Refract's normative **`HierGen`** (`mode = .hier_gen`) implements **Eager Teacher-Forced HierGen** (consistent with P1 Section 2.3.2 and Appendix C.3's *"standard teacher-forced execution, i.e., HierGen"*):

Starting with `next_logits` ready to sample token $t_{\text{new}}$ at global position $p$ (having ingested prefix `t[0..p-1]`):

1. Sample $t_{\text{new}}$ from `next_logits` (increment `tokens_emitted`).
2. If $t_{\text{new}} == \text{EOS}$ and `!ignore_eos`: **stop immediately** (do NOT roll over or pad).
3. Append $t_{\text{new}}$ to `pending_tokens` (length becomes $r_1' = r_1 + 1$).
4. **Case A — Intra-chunk token ($r_1' < C_1$)**:
   - Feed `[dec_embed(t_new)]` (1 step) into $\mathcal{G}_\theta^{(1)}$ using `local_kv[1]` (cache grows by 1, now $R_1 + r_1'$).
   - Project output via `lm_head` $\to$ `next_logits` (predicting $t_{p+1}$).
   - **Zero encoder invocations!** (Do NOT re-encode on every token!)
5. **Case B — Level-1 chunk boundary ($r_1' == C_1$)**:
   - **Bottom-up cascade** (find highest level $l_{\max} \in [1, L]$ whose chunk completes at this token, i.e., $(p + 1) \bmod C_{\le l} == 0$):
     - Encode `pending_tokens[0..C_1-1]` via `enc_embed` + $\mathcal{C}_\theta^{(1)}$ + $\text{STEP}_{\mathcal{F}_\theta^{(1)}}(\cdot, \text{KV}^{(1)})$ $\to X_{\text{new}}^{(1)}$ (increment `enc_invocations[1]`, `kv_updates[1]`). Clear `pending_tokens`.
     - Append $X_{\text{new}}^{(1)}$ to `open_enc_states[2]` (if $L \ge 2$).
     - For $l = 2 \dots l_{\max}$:
       - Encode `open_enc_states[l][0..C_l-1]` via $\mathcal{C}_\theta^{(l)}$ + $\text{STEP}_{\mathcal{F}_\theta^{(l)}}(\cdot, \text{KV}^{(l)})$ $\to X_{\text{new}}^{(l)}$ (increment `enc_invocations[l]`, `kv_updates[l]`). Clear `open_enc_states[l]`.
       - If $l < L$: append $X_{\text{new}}^{(l)}$ to `open_enc_states[l + 1]`.
   - **Top-down refresh**:
     - If $l_{\max} == L$:
       - **Meta-context rollover**: Reset `local_kv[L]`; run prefix step $U^{(L)} = \mathcal{U}_\theta^{(L)}(X_{\text{new}}^{(L)})$ into $\mathcal{G}_\theta^{(L)}$ (`local_kv[L]` len $= R_L$) $\to$ `cond` $= \hat{X}_{\text{next}}^{(L-1)}$.
     - Else ($l_{\max} < L$):
       - At level $l_{\text{adv}} = l_{\max} + 1$: feed 1 step `[X_new^(l_max)]` into $\mathcal{G}_\theta^{(l_{\text{adv}})}$ using existing `local_kv[l_adv]` $\to$ `cond` $= \hat{X}_{\text{next}}^{(l_{\max})}$.
     - For $l = l_{\max} \dots 1$:
       - Reset `local_kv[l]`; compute $U^{(l)} = \mathcal{U}_\theta^{(l)}(\text{cond})$; run prefix step ($R_l$ vectors) through $\mathcal{G}_\theta^{(l)}$ (`local_kv[l]` len $= R_l$) $\to$ new `cond` (or $\hat{X}^{(0)}$ at $l=1$).
     - Project $\hat{X}^{(0)}$ via `lm_head` $\to$ `next_logits` (predicting $t_{p+1}$).

**Cached-vs-Uncached Parity Invariant (Convention P)**:
- Under Convention P (§2.3), uncached `forward(t[0..T-1])` (§4.1 Step 5) outputs `logits[p]` predicting `t[p]` from strict prefix `t[0..p-1]`.
- After cached `HierGen` ingests `t[0..p]`, its emitted `next_logits` predicts `t[p+1]` from `t[0..p]`, which is **mathematically identical** to `forward([t[0..p], dummy])[p+1]` (for any valid `dummy` token ID, by causality) AND to uncached prefill on `t[0..p]`.
- Over any rollout starting from prompt `t[0..T_p-1]` that generates tokens `t[T_p..T-1]`, the sequence of pre-sample `next_logits` emitted before sampling each token `p = T_p .. T-1` MUST match `forward(t[0..T-1])[T_p..T-1]` within FP32 tolerance.

**Distinction from Formal Appendix B.2 Def. B.2 Meta-Context HierGen (`.hier_gen_meta`)**:
- In **Eager Teacher-Forced HierGen** (`.hier_gen`, normative), `Enc(l=1)` refreshes $X^{(1)}$ every $C_1$ tokens and feeds it into $\mathcal{G}_\theta^{(2)}$; consequently, on arbitrary non-consistent weights, `.hier_gen` diverges from `RecGen` after the first $C_1$ generated tokens.
- In P1 Appendix B.2 **Definition B.2 (Formal Meta-Context HierGen)** (optional diagnostic mode `.hier_gen_meta`), the top-down decoder stack runs hat-fed (identical to `RecGen`) for an entire meta-context $B = C_{\le L}$ tokens, and bottom-up re-encoding through $\mathcal{E}_\theta^{(1 \dots L)}$ runs **only** at meta-context boundaries $g \to g+1$ to produce $A_{g+1}^{(L)}$. On a meta-aligned prompt ($B \mid T_p$), `.hier_gen_meta` is bit-identical to `RecGen` across the **entire first generated meta-context** ($B$ tokens) even on non-consistent weights, diverging only after the first top-level encoder update $X_{g+1}^{(L)}$.

### 5.3 `RecGen` Exact Decode Schedule

After prefill and release of encoder levels $1 \dots L-1$ (Section 5.1 Step 3), **zero calls** are ever made to `enc_embed`, $\mathcal{C}_\theta^{(1 \dots L-1)}$, or $\mathcal{F}_\theta^{(1 \dots L-1)}$ during ordinary generation! Only `open_bottleneck` (at level $L$, capacity $C_L$) and `active_rec_state[1..L-1]` (one vector per level) are maintained beyond `KV^(L)` and `local_kv[1..L]`.

There are two equivalent execution schedules for `RecGen` (producing **bit-identical** token distributions given the same RNG seed):

1. **Sequential-Token `RecGen` (minimal memory, simple reference for G3)**:
   - Identical to Section 5.2 for intra-chunk tokens ($r_1' < C_1$). At every level-1 chunk boundary ($r_1' == C_1$, letting $l_{\max} \in [1, L]$ be the highest level satisfying $(p + 1) \bmod C_{\le l} == 0$):
     - **Never call $\mathcal{E}_\theta^{(1 \dots L-1)}$!** Clear `pending_tokens`.
     - **Bottleneck capture (single clean rule for all $L \ge 2$)**: If $l_{\max} \ge L - 1$ (covering **both** $l_{\max} == L - 1$ and $l_{\max} == L$, i.e., a level-$(L-1)$ chunk just completed), append `active_rec_state[L - 1]` to `open_bottleneck`. (Invariant: `open_bottleneck.len` reaches $C_L$ **if and only if** $l_{\max} == L$, with zero double-appends and exact handling of partial prompts where `open_bottleneck` started with $r_L$ prompt vectors!)
     - **Case $l_{\max} < L$**:
       - At level $l_{\text{adv}} = l_{\max} + 1$: feed 1 step `[active_rec_state[l_max]]` into $\mathcal{G}_\theta^{(l_{\text{adv}})}$ (updating `local_kv[l_adv]`) $\to$ store output as updated `active_rec_state[l_max]` and set `cond = active_rec_state[l_max]`.
       - For $l = l_{\max} \dots 1$: reset `local_kv[l]`; compute $U^{(l)} = \mathcal{U}_\theta^{(l)}(\text{cond})$; run prefix step ($R_l$ vectors) through $\mathcal{G}_\theta^{(l)}$ (`local_kv[l]` len $= R_l$) $\to$ if $l \ge 2$, store output as `active_rec_state[l - 1]` and set `cond = active_rec_state[l - 1]`; at $l = 1$, project $\hat{X}^{(0)}$ via `lm_head` $\to$ `next_logits`.
     - **Case $l_{\max} == L$ (meta-context complete; `open_bottleneck.len == C_L`)**:
       - Form top-level input summary directly from `open_bottleneck`:
         $$\hat{A}_{\text{new}}^{(L)} := \mathcal{C}_\theta^{(L)}\!\left(\text{open\_bottleneck}[0 \dots C_L - 1]\right).$$
       - Advance **only** the top-level causal encoder:
         $$\left(X_{\text{new}}^{(L)},\; \text{KV}_{\le g+1}^{(L)}\right) = \text{STEP}_{\mathcal{F}_\theta^{(L)}}\!\left(\hat{A}_{\text{new}}^{(L)},\; \text{KV}_{\le g}^{(L)}\right)$$
         (increment `enc_invocations[L]`, `kv_updates[L]`, `recgen_bottleneck_updates`).
       - Clear `open_bottleneck` (`len = 0`), set `cond = X_new^(L)`, and for $l = L \dots 1$: reset `local_kv[l]`, run prefix step on $U^{(l)} = \mathcal{U}_\theta^{(l)}(\text{cond})$ through $\mathcal{G}_\theta^{(l)}$, storing `active_rec_state[l - 1]` for $l \ge 2$ and projecting $\hat{X}^{(0)}$ via `lm_head` $\to$ `next_logits` at $l = 1$.
2. **Chunk-Parallel `RecGen` (high-throughput production schedule for G4/G6)**:
   - Once at a full meta-context boundary (after finishing any trailing partial prompt meta-context):
     1. Run $\mathcal{G}_\theta^{(L)}$ for $C_L$ local autoregressive steps on $U^{(L)}$ (feeding $\hat{X}_{<j}^{(L-1)}$) to obtain the complete bottleneck block $\hat{X}_{I_{g+1}^{(L)}}^{(L-1)} \in \mathbb{R}^{C_L \times D_{L-1}}$.
     2. **In parallel**:
        - **(Branch A — Top-level state advance)**: Compute $\hat{A}_{g+1}^{(L)} = \mathcal{C}_\theta^{(L)}(\hat{X}_{I_{g+1}^{(L)}}^{(L-1)})$ and invoke $\text{STEP}_{\mathcal{F}_\theta^{(L)}}(\hat{A}_{g+1}^{(L)}, \text{KV}_{\le g}^{(L)}) \to X_{g+1}^{(L)}$.
        - **(Branch B — Parallel tree decode)**: Expand $\hat{X}_{I_{g+1}^{(L)}}^{(L-1)}$ down through levels $L-1 \dots 1$, batching all $C_L \cdots C_2$ level-1 chunks in parallel across $C_1$ local token steps to sample all $B = C_{\le L}$ candidate tokens $t_{J_{g+1}}$.
     3. Commit sampled tokens in strict sequence order `0 .. B - 1`, stopping at the **first EOS** (discarding any speculative tokens in later parallel chunks and recording `speculative_tokens_discarded_on_eos`).
     4. Discard all local decoder KV caches `local_kv[1..L]`.

### 5.4 Theorem B.6 Conditions and General-$L$ Equivalence

Per P1 Appendix B (Assumption B.1, Definition B.4, Lemma B.5, Theorem B.6):
- **Assumption B.1**: $\text{STEP}_{\mathcal{F}_\theta^{(L)}}(A, \text{KV})$ is deterministic given its inputs (holds for deterministic causal Transformer + KV cache).
- **Sufficient condition for exact equivalence ($p_\theta^{\text{Rec}} = p_\theta^{\text{Hier}}$)**:
  - Against **Formal Def. B.2 Meta-Context HierGen** (`.hier_gen_meta`): **Bottleneck recursive consistency** (Definition B.4), $\hat{X}_{I_g^{(L)}}^{(L-1)} = X_{I_g^{(L)}}^{(L-1)}$ for all $g \in [G]$, is sufficient for ALL $L \ge 2$ (verbatim Theorem B.6).
  - Against **Normative Eager Teacher-Forced HierGen** (`.hier_gen`, §5.2):
    - For **$L = 2$** (normative published depth): **Bottleneck recursive consistency** ($\hat{X}^{(1)} = X^{(1)}$) is sufficient, matching Theorem B.6 verbatim.
    - For **$L \ge 3$**: Recursive consistency must hold at **every latent interface** $l \in \{2, \dots, L\}$, i.e., $\hat{X}^{(l-1)} = X^{(l-1)}$ for all $l = 2 \dots L$ (see `research/PAPER_DISCREPANCIES.md` §D-3).
- **Learned models**: Real trained models satisfy recursive consistency only approximately ($\mathcal{L}_{\text{rec}} > 0$). Refract MUST NOT promise bit-identical output between `HierGen` and `RecGen` on learned weights; instead it MUST provide drift diagnostics (per-step cosine distance $D(\hat{X}^{(L-1)}, X^{(L-1)})$, logit KL/L∞ divergence, and token-agreement rate).

### 5.5 Mandatory Instrumentation Counters

Every generation session MUST maintain and expose a `GenerationTraceCounters` struct:

```
struct GenerationTraceCounters {
    // Bottom-up encoder invocations per level (0-based index lvl = l - 1)
    enc_prefill_invocations: [MAX_LEVELS]u64,
    enc_decode_invocations:  [MAX_LEVELS]u64,   // MUST be 0 for lvl < L-1 in pure RecGen!
    enc_kv_updates:          [MAX_LEVELS]u64,

    // Top-down decoder invocations per level
    converter_invocations:   [MAX_LEVELS]u64,
    dec_local_steps:         [MAX_LEVELS]u64,
    dec_kv_resets:           [MAX_LEVELS]u64,

    // RecGen-specific & token accounting
    recgen_bottleneck_updates: u64,
    tokens_prefilled:          u64,
    tokens_emitted:            u64,
    speculative_tokens_discarded_on_eos: u64,

    // Explicit fallback tracking (MUST be 0 during ordinary RecGen)
    fallback_to_hiergen_count: u64,
    fallback_reason:           FallbackReason, // .none | .multiturn_append | .explicit_partial_align
}
```

- **Opt-in drift tracing**: Storing bottleneck tensors $\hat{X}^{(L-1)}$ across meta-contexts for HierGen-vs-RecGen drift diagnostics MUST be opt-in (`enable_drift_trace = false` by default) so ordinary RecGen does not retain hidden $O(T / C_{\le L})$ diagnostic buffers.

### 5.6 Explicit Fallback Rules (Zero Silent Fallbacks)

RecGen MUST NEVER silently call bottom-up encoder levels $1 \dots L-1$ during ordinary decode. Legitimate fallbacks are strictly enumerated and MUST increment `fallback_to_hiergen_count` and record `fallback_reason`:
1. `multiturn_append`: Caller appends new external user tokens to an existing RecGen session. Allowed ONLY if session was configured with `retain_encoder_for_multiturn = true`; otherwise MUST fail explicitly with `error.EncoderReleasedForRecGen`. When allowed, performs an explicit counted re-prefill/HierGen alignment on the appended tokens before resuming RecGen.
2. `explicit_partial_align`: Caller explicitly configures `recgen_partial_prompt_policy = .hiergen_until_meta_boundary` (non-default; default is `.encoder_free_hybrid` per Section 5.1 Step 3, which has `fallback_to_hiergen_count == 0`).
3. Any `enc_decode_invocations[lvl] > 0` for `lvl < L - 1` with `fallback_to_hiergen_count == 0` in RecGen mode is a **hard test failure** (Gate G3 acceptance criterion).

---

## 6. Runtime Edge Cases, Cache Lifetimes, and Residency Contract

### 6.1 Boundary & Length Edge Cases (Mandatory Test Coverage)

All of the following input lengths MUST be explicitly supported and tested against uncached reference execution (for every level $l \in [L]$ with stride $S_l = C_{\le l}$):

| Case | Prompt $T_p$ | Normative Behaviour |
|---|---|---|
| Empty input | $T_p = 0$ | **Forward/loss**: `logits` shape `[0, V]`; loss returns `error.InsufficientTokensForLoss` (requires $T \ge 2$). **Generation prefill**: valid unconditional start from $X_0^{(L)}$; `KV^(1..L)` len `0`; emits `logits[0]` for $t_0$. |
| Single token | $T_p = 1$ | Zero complete chunks at all levels (`KV^(1..L)` len `0`). Token `t[0]` sits in `pending_tokens` (`r_1 = 1`); `local_kv[1]` len $= R_1 + 1$; emits `logits[1]` for $t_1$. |
| Level-$l$ boundary $- 1$ | $T_p = S_l - 1$ | Last token before rollover; generating 1 token triggers rollover across levels $1 \dots l$. |
| Level-$l$ exact boundary | $T_p = S_l$ | Chunk at levels $1 \dots l$ already closed in prefill (`r_1 = ... = r_l = 0`); `local_kv[1..l]` contain ONLY $R_k$ prefix entries; emits first token of next chunk. |
| Level-$l$ boundary $+ 1$ | $T_p = S_l + 1$ | 1 token in newly opened chunk (`r_1 = 1`); `local_kv[1]` len $= R_1 + 1$. |
| Arbitrary non-divisible | $T_p = m B + d$, $0 < d < B$ | Handled identically by Section 5.1; zero left-padding fabrication. |
| Ragged batches (padding policy) | Varying $T_p^{(b)}$ | **Left-padding is explicitly rejected** (`error.UnsupportedLeftPadding`) because left-padding shifts chunk/meta-context boundaries across every level $l = 1 \dots L$. Ragged batches MUST use **right-padding + explicit per-row token/chunk validity masks** only. |

### 6.2 Incremental Append (Multi-Turn / Streaming Prompt)

- **`HierGen`**: Appending $K$ new tokens feeds them one by one (or in chunk-aligned batches) through the exact same state machine as Section 5.2 (without sampling), advancing `pending_tokens`, `KV^(1..L)`, and `local_kv[1..L]`. Incremental append of `prompt_A` followed by `prompt_B` MUST produce logits identical to single-shot prefill of `concat(prompt_A, prompt_B)`.
- **`RecGen`**: If encoder weights/caches were released (`retain_encoder_for_multiturn = false`), `append_tokens()` MUST return `error.EncoderReleasedForRecGen`. If `retain_encoder_for_multiturn = true`, `append_tokens()` performs an explicit fallback (increments `fallback_to_hiergen_count` with `.multiturn_append`).

### 6.3 EOS, Context Limits, Reset, and Cancellation

- **EOS within a chunk**: Stop immediately upon sampling EOS (unless `ignore_eos = true`); do not pad or trigger post-EOS rollovers. In chunk-parallel RecGen, truncate at the first EOS in sequence order and discard later speculative tokens.
- **Context limit ($T_{\max}$)**:
  - Each encoder level $l$ has hard KV capacity $M_{l,\max} = \lfloor T_{\max} / C_{\le l} \rfloor$.
  - Attempting to prefill $T_p > T_{\max}$ or decode past $T_{\max}$ MUST stop cleanly with stop-reason `.context_limit` or return `error.ContextLengthExceeded`. Never wrap RoPE indices or overwrite KV slots.
- **Reset (`session.reset()`)**: Zeros all KV lengths (`enc_kv_len[0..L-1] = 0`, `local_kv_len[0..L-1] = 0`), clears `pending_tokens`, `open_enc_states`, `open_bottleneck`, and `GenerationTraceCounters`. Post-reset execution MUST be bit-identical to a freshly constructed session.
- **Cancellation (`session.cancel()`)**: Aborts at the next token/chunk boundary, releases per-session KV buffers, and guarantees zero side effects on concurrent sessions.
- **Concurrent batch chunk-phase isolation**: Sessions batched together in a single GPU step MUST NOT share mismatched chunk rollover phases or encoder KV lengths silently. The scheduler MUST either group sessions into **exact-signature cohorts** matching `(mode, chunk_phase[0..L-1], enc_kv_len[0..L-1])` OR pass explicit per-row KV lengths, RoPE offsets, and per-level rollover masks into batched kernels (never letting one session's rollover corrupt another session's local or global state).

### 6.4 Per-Level State Persistence and Cache Lifetimes

| State Object | Mode | Lifetime | Logical Size (per batch item, per level $l$) |
|---|---|---|---|
| `KV^(l)` ($l = 1 \dots L-1$) | `HierGen` | Persistent across entire session (grows up to $M_{l,\max}$) | $2 \cdot N_{\text{enc}, l} \cdot M_l \cdot n_{kv, l} \cdot d_{h, l} \cdot \text{sizeof(dtype)}$ |
| `KV^(l)` ($l = 1 \dots L-1$) | `RecGen` | **Prefill-only; freed immediately after prefill** | $0$ during decode |
| `KV^(L)` (top level) | Both | Persistent across entire session (grows up to $M_{L,\max}$) | $2 \cdot N_{\text{enc}, L} \cdot M_L \cdot n_{kv, L} \cdot d_{h, L} \cdot \text{sizeof(dtype)}$ |
| `local_kv[l]` ($l = 1 \dots L$) | Both | **Chunk-local; invalidated/reset on every level-$l$ chunk rollover** | $\le 2 \cdot N_{\text{dec}, l} \cdot (R_l + C_l - 1) \cdot n_{kv, l} \cdot d_{h, l} \cdot \text{sizeof(dtype)}$ ($O(1)$ in $T$) |
| `open_enc_states[l]` | `HierGen` | Cleared on every level-$l$ chunk rollover | $\le (C_l - 1) \cdot D_{l-1} \cdot \text{sizeof(dtype)}$ |
| `open_bottleneck` | `RecGen` | Cleared on every meta-context rollover | $\le C_L \cdot D_{L-1} \cdot \text{sizeof(dtype)}$ |

### 6.5 Encoder Residency Release Conditions (Measurable Objective)

Per P1 Section 2.3.3 ("halving the GPU-resident model footprint") and Mandate Section 11:
- **Releasable weight group** (`encoder_lower_weights`): `enc_embed`, $\mathcal{C}_\theta^{(1 \dots L-1)}$, and $\mathcal{F}_\theta^{(1 \dots L-1)}$. (Note: $\mathcal{C}_\theta^{(L)}$ and $\mathcal{F}_\theta^{(L)}$ MUST remain resident for RecGen!)
- **Release precondition**: All active sessions on the engine have finished prefill, are in `RecGen` mode, and have `retain_encoder_for_multiturn == false`.
- **Verification**: Refract MUST NOT claim residency savings unless Metal buffers for `encoder_lower_weights` and `KV^(1..L-1)` are actually released (reference count drops to 0 / `MTLBuffer` deallocated or purged) and verified via device allocated-byte counters.

---

## 7. Training Objective and Evaluation Metrics (P1 Section 2.2)

### 7.1 Combined Loss

$$\mathcal{L}_{\text{PHOTON}}(\theta; \mathcal{D}) = \mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}, \qquad \alpha \ge 0.$$

1. **Next-Token Negative Log-Likelihood ($\mathcal{L}_{\text{token}}$)**:
   $$\mathcal{L}_{\text{token}} = -\frac{1}{|\mathcal{I}_{\text{valid}}|} \sum_{p \in \mathcal{I}_{\text{valid}}} \log \text{softmax}(\text{logits}[p])_{t_p}$$
   where for a divisible unpadded sequence of length $T$, $\mathcal{I}_{\text{valid}} = \{1, \dots, T-1\}$ (matching P1's $-\sum_{i=1}^{T-1} \log p_\theta(t_{i+1} \mid t_{1:i})$, mean-reduced for mini-batch optimization and PPL).
   - **Perplexity invariant**: $\text{PPL} := \exp(\mathcal{L}_{\text{token}})$ MUST ALWAYS use token NLL alone, never including $\alpha \mathcal{L}_{\text{rec}}$.
2. **Recursive Consistency Loss ($\mathcal{L}_{\text{rec}}$; P1 Eq. 1)**:
   For active reconstruction levels $\mathcal{S}$:
   $$\mathcal{L}_{\text{rec}} = \frac{1}{|\mathcal{S}|} \sum_{l \in \mathcal{S}} \frac{1}{M_{l-1}} \sum_{k=0}^{M_{l-1} - 1} \left(1 - \frac{\langle \hat{X}_k^{(l-1)},\; X_k^{(l-1)} \rangle}{\max\!\left(\|\hat{X}_k^{(l-1)}\|_2 \cdot \|X_k^{(l-1)}\|_2,\; \varepsilon\right)}\right)$$
   with $\varepsilon = 10^{-8}$ (FP32) to guard against zero vectors.
   - **Active level set $\mathcal{S}$**:
     - When $D_0^{\text{enc}} \neq D_0^{\text{dec}}$ (all published Tables 16–18 configs, where $D_0^{\text{enc}} = D/C_1$): $\mathcal{S} = \{2, \dots, L\}$ (for $L=2$, solely the bottleneck $l=2$ comparing $\hat{X}^{(1)}$ to $X^{(1)}$; cosine distance between $\mathbb{R}^{D_0^{\text{dec}}}$ and $\mathbb{R}^{D_0^{\text{enc}}}$ is ill-typed; see `research/PAPER_DISCREPANCIES.md` §D-4).
     - When $D_0^{\text{enc}} == D_0^{\text{dec}}$: $\mathcal{S} = \{2, \dots, L\}$ by default, optionally $\{1, \dots, L\}$ via explicit config `rec_loss_include_token_level = true`.
   - **Reduction & pad invariance**: Averaged per valid (non-padded) position, per valid chunk, and per active level (bounded in $[0, 2]$, starting near $1.0$ at random initialization — verified directly from P1 Figure 5a/5b and Tables 3 & 7). Any padded positions/chunks in variable-length batches MUST be masked out so $\mathcal{L}_{\text{rec}}$ is strictly pad-invariant.
   - **Gradient flow**: Joint gradient flow into both $\hat{X}^{(l-1)}$ and $X^{(l-1)}$ by default (matching P1 Eq. 1 and Appendix C.1/C.3 behaviour); optional `rec_loss_stop_grad_target = true` flag supported for ablations.
   - **Published $\alpha$ regimes**:
     - Main P1 Table 2 experiments: $\alpha = 0.0$ (note: P1 Appendix C.3 observes $\mathcal{L}_{\text{rec}}$ decreases even at $\alpha = 0.0$).
     - Appendix C.1 ablation: $\alpha \in \{0.0, 0.1, 0.2, 0.3, 0.4\}$ (peak zero-shot accuracy at $\alpha = 0.3$; PPL degrades at $\alpha = 0.4$).
     - Appendix C.4 YaRN experiment: $\alpha = 0.25$.
3. **RecGen Likelihood Caveat (P1 Appendix C.3)**:
   Teacher-forced perplexity and zero-shot likelihood evaluation measure **`HierGen`**, NOT `RecGen`. P1 explicitly leaves rigorous likelihood evaluation of `RecGen` as open future work; Refract reports `HierGen` PPL and `RecGen`-vs-`HierGen` divergence separately.

---

## 8. Published Model Configurations & Exact Parameter Accounting

### 8.1 General Parameter Verification Formula

For any Refract PHOTON configuration with $L$ levels, vocabulary $V$, encoder token dim $D_0^{\text{enc}}$, decoder token dim $D_0^{\text{dec}}$, per-level hidden dims $D_l$, FFN dims $d_{\text{ff}, l}$, head counts $(n_{h,l}, n_{kv,l}, d_{h,l})$, encoder/decoder layer counts $(N_{\text{enc}, l}, N_{\text{dec}, l})$, chunk lengths $C_l$, prefix lengths $R_l$:

$$P_{\text{total}} = V D_0^{\text{enc}} + V D_0^{\text{dec}} + V D_0^{\text{dec}} + P_{\text{start}} + \sum_{l=1}^{L} \Big( P_{\text{chunk}}^{(l)} + P_{\text{stack}}^{\text{enc}, (l)} + P_{\text{conv}}^{(l)} + P_{\text{stack}}^{\text{dec}, (l)} \Big)$$

where:
- $P_{\text{start}} = D_L$ if `start_latent_mode == learned` else `0` (Tables 16–18 totals correspond to `P_start = 0`),
- $P_{\text{chunk}}^{(1)} = 0$ (`concat`, requiring $D_1 = C_1 D_0^{\text{enc}}$),
- $P_{\text{chunk}}^{(l)} = C_l D_{l-1} D_l + C_l D_{l-1} + D_l$ for $l \ge 2$ (`rmsnorm_linear` / `pos_linear`),
- $P_{\text{conv}}^{(l)} = R_l D_l D_{l-1}^{\text{dec}} + R_l D_{l-1}^{\text{dec}}$,
- $P_{\text{stack}}^{(l)} = N_l \big(2 D_l (n_{h,l} d_{h,l}) + 2 D_l (n_{kv,l} d_{h,l}) + 3 D_l d_{\text{ff}, l} + 2 D_l\big) + D_l$.

### 8.2 Published P1 Appendix D Configurations (Tables 16–18, $L=2, C=(4,4), R=(2,2)$)

> **1.2B Table 18 Resolution**: Both converters in 1.2B use `in_d = 1920, out_d = 1920, R_l = 2` (`7,376,640` params each), resolving the Table 18 label typos (`9728/2432` and `2432/2432`); full proof in [`research/PAPER_DISCREPANCIES.md`](../research/PAPER_DISCREPANCIES.md) §D-1.

| Component / Parameter | 600M (Table 16) | 900M (Table 17) | 1.2B (Table 18, resolved) | Exact Formula |
|---|---:|---:|---:|---|
| Vocabulary $V$ | 32,000 | 32,000 | 32,000 | — |
| $D_0^{\text{enc}}$ / $D_{\text{core}}$ / $d_{\text{ff}}$ | 416 / 1664 / 4096 | 448 / 1792 / 4608 | 480 / 1920 / 5120 | $D_0^{\text{enc}} = D / 4$ |
| $n_h$ / $n_{kv}$ / $d_h$ | 32 / 32 / 52 | 32 / 32 / 56 | 32 / 32 / 60 | $n_h d_h = D$ |
| Layers per stack ($N_{\text{enc}} = N_{\text{dec}}$) | 4 | 5 | 6 | 4 stacks total |
| Enc ($l=1$) Embedder | 13,312,000 | 14,336,000 | 15,360,000 | $V \cdot (D/4)$ |
| Enc ($l=1$) Ctx Chunker (`concat`) | 0 | 0 | 0 | $0$ |
| Enc ($l=1$) Ctx Encoder | 126,106,240 | 188,108,032 | 265,445,760 | $N(4D^2 + 3Dd_{\text{ff}} + 2D) + D$ |
| Enc ($l=2$) Ctx Chunker (`rmsnorm_linear`) | 11,083,904 | 12,854,016 | 14,755,200 | $4D^2 + 5D$ |
| Enc ($l=2$) Ctx Encoder | 126,106,240 | 188,108,032 | 265,445,760 | $N(4D^2 + 3Dd_{\text{ff}} + 2D) + D$ |
| Dec ($l=2$) Ctx Converter ($R_2=2$) | 5,541,120 | 6,426,112 | 7,376,640 | $2D^2 + 2D$ |
| Dec ($l=2$) Ctx Decoder | 126,106,240 | 188,108,032 | 265,445,760 | $N(4D^2 + 3Dd_{\text{ff}} + 2D) + D$ |
| Dec ($l=1$) Ctx Converter ($R_1=2$) | 5,541,120 | 6,426,112 | 7,376,640 | $2D^2 + 2D$ |
| Dec ($l=1$) Embedder | 53,248,000 | 57,344,000 | 61,440,000 | $V \cdot D$ |
| Dec ($l=1$) Ctx Decoder | 126,106,240 | 188,108,032 | 265,445,760 | $N(4D^2 + 3Dd_{\text{ff}} + 2D) + D$ |
| Dec ($l=1$) LM Head | 53,248,000 | 57,344,000 | 61,440,000 | $V \cdot D$ |
| **Table Total (`start_latent_mode=zeros`)** | **646,399,104** | **907,162,368** | **1,229,531,520** | **Exact 100% match to Tables 16–18** |
| Total with learned $X_0^{(2)}$ ($+D$) | 646,400,768 | 907,164,160 | 1,229,533,440 | $+D_L$ |

- **Published training reference (Appendix D.1)**: Pile-uncopyrighted (134,217,728,000 tokens; 177,008,913 documents), LLaMA tokenizer ($V=32,000$), context $T=2048$, batch $256$, 1 epoch, Adam ($\text{lr}=3\times 10^{-4}$, 3,000 warmup steps), main $\alpha=0.0$, NVIDIA DGX H200.
- **2.4B exploratory scale (Appendix C.6, Table 9)**: Qwen3-based PHOTON trained on RefinedWeb (664B tokens, context 4096, evaluated at 2048). Per-module dimensions for the 2.4B model are NOT published in P1; deferred until after core LLaMA-based PHOTON milestones pass.

### 8.3 Recommended Tiny Deterministic Test Configurations (Gates G1–G5)

All tiny test configs use `chunker_type[l>=2] = rmsnorm_linear`, `start_latent_mode = learned`, `rms_norm_eps = 1e-5`, `rope_theta = 10000.0`, FP32 reference weights:

| Config Name | $L$ | $C_1 \dots C_L$ ($B$) | $R_1 \dots R_L$ | $V$ | $D_0^{\text{enc}}$ / $D$ / $d_{\text{ff}}$ | $n_h$ / $n_{kv}$ / $d_h$ | $N$ | Exact Params | Primary Test Role |
|---|---:|---|---|---:|---|---|---:|---:|---|
| `tiny-L1` | 1 | `[4]` (4) | `[2]` | 64 | 8 / 32 / 64 | 4 / 4 / 8 | 2 | **48,032** | $L=1$ Block-Transformer reduction; explicit RecGen dim-mismatch rejection |
| `tiny-L2-uniform` | 2 | `[4, 4]` (16) | `[2, 2]` | 64 | 8 / 32 / 64 | 4 / 4 / 8 | 2 | **95,680** | Mirrors published $L=2, (4,4)$ topology; causality, cache parity, boundaries |
| `tiny-L2-nonuniform` | 2 | `[2, 3]` (6) | `[2, 1]` | 64 | 16 / 32 / 64 | 4 / 4 / 8 | 2 | **94,080** | Catches hardcoded $C_1=C_2$, $C_l=4$, or $R_l=2$ bugs |
| `tiny-L3-nonuniform` | 3 | `[2, 3, 2]` (12) | `[2, 2, 2]` | 64 | 16 / 32 / 64 | 4 / 2 / 8 | 1 | **72,704** | Arbitrary depth $L=3$, nonuniform chunks, GQA ($n_{kv} < n_h$) |
| `tiny-L2-exact-rec` | 2 | `[2, 2]` (4) | `[2, 2]` | 32 | 8 / 16 / 32 | 2 / 2 / 8 | 1 | **13,376** | Gate G3 Theorem B.6 exact-consistency fixture ($\hat{X}^{(1)} \equiv X^{(1)}$) |

#### Per-Module Parameter Breakdown for Tiny Configs (Independent Verification)

- `tiny-L1`: `enc_embed` 512 + `enc[1]` 20,640 + `start_latent` 32 + `conv[1]` 2,112 + `dec_embed` 2,048 + `dec[1]` 20,640 + `lm_head` 2,048 = **48,032**.
- `tiny-L2-uniform`: `enc_embed` 512 + `enc[1]` 20,640 + `chunker[2]` 4,256 + `enc[2]` 20,640 + `start_latent` 32 + `conv[2]` 2,112 + `dec[2]` 20,640 + `conv[1]` 2,112 + `dec_embed` 2,048 + `dec[1]` 20,640 + `lm_head` 2,048 = **95,680**.
- `tiny-L2-nonuniform`: `enc_embed` 1,024 + `enc[1]` 20,640 + `chunker[2]` 3,200 + `enc[2]` 20,640 + `start_latent` 32 + `conv[2]` 1,056 + `dec[2]` 20,640 + `conv[1]` 2,112 + `dec_embed` 2,048 + `dec[1]` 20,640 + `lm_head` 2,048 = **94,080**.
- `tiny-L3-nonuniform`: `enc_embed` 1,024 + `chunker[2]` 3,200 + `chunker[3]` 2,144 + `start_latent` 32 + $3 \times$ `conv` (6,336) + `dec_embed` 2,048 + `lm_head` 2,048 + $6 \times$ GQA stack (55,872) = **72,704**.
- `tiny-L2-exact-rec`: `enc_embed` 256 + `chunker[2]` 560 + `start_latent` 16 + $2 \times$ `conv` (1,088) + `dec_embed` 512 + `lm_head` 512 + $4 \times$ stack (10,432) = **13,376**.

### 8.4 Constructing the Synthetic Exact-Consistency Fixture (Gate G3)

To verify Theorem B.6 without requiring a trained checkpoint:
- Construct a `tiny-L2-exact-rec` weight fixture where the encoder stack $\mathcal{F}_\theta^{(1)}$ and decoder stack $\mathcal{G}_\theta^{(2)}$ satisfy an **exact algebraic RMSNorm fixed point** yielding $\hat{X}_k^{(1)} \equiv X_k^{(1)} \equiv v_0$ identically:
  1. Choose $v_0 := \mathbf{1}_D \in \mathbb{R}^{D}$ (so $\text{RMS}(v_0) = 1.0$ exactly).
  2. Set every row of `enc_embed.weight` to $\mathbf{1}_{D_0^{\text{enc}}}$, so `chunker[1]` (`concat`) produces $A_k^{(1)} = v_0 = \mathbf{1}_D$ for every chunk $k$.
  3. On both `enc[1]` ($\mathcal{F}_\theta^{(1)}$) and `dec[2]` ($\mathcal{G}_\theta^{(2)}$): zero the residual output projections ($W_o = 0$, $W_{\text{down}} = 0$ on every layer) so all transformer layers act as exact identity maps, and set `final_norm.weight` $= \sqrt{1 + \epsilon}\,\mathbf{1}_D$ (where $\epsilon = \text{rms\_norm\_eps} = 10^{-5}$). Because
     $$\text{RMSNorm}(v_0;\; \sqrt{1 + \epsilon}\,\mathbf{1}_D) = \frac{\mathbf{1}_D}{\sqrt{1 + \epsilon}} \odot \sqrt{1 + \epsilon}\,\mathbf{1}_D = \mathbf{1}_D = v_0,$$
     $v_0$ is an exact fixed point of both `enc[1]` and `dec[2]` to FP32 machine epsilon ($\sim 10^{-7}$)!
  4. Set `conv[2].weight = 0` and `conv[2].bias = [v_0; v_0]` (concatenated $R_2$ copies of $v_0$), so $U^{(2)} = [v_0, v_0]$ identically for every meta-context.
  5. Keep `conv[1]`, `dec_embed`, `dec[1]`, and `lm_head` (plus `chunker[2]` and `enc[2]`) as non-trivial deterministic seeded random weights so token logits and sampled tokens are rich and non-constant!
  *(Note: The identical fixed-point construction generalizes directly to $L = 3$ by applying Step 3–4 on `enc[1..2]` and `dec[2..3]`.)*
- **Acceptance**: On this fixture, `HierGen` (both `.hier_gen` and `.hier_gen_meta`) and `RecGen` MUST produce identical logits (within FP32 `1e-5` tolerance; actual drift $\le 10^{-6}$) and identical greedy/seeded sampled tokens over $\ge 4$ meta-contexts, while `RecGen` reports `enc_decode_invocations[0] == 0` and `fallback_to_hiergen_count == 0`.
