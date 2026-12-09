# ADR-0007: Trainable DeepSeek-V3.2-Style Lightning Indexer for 3-Branch Sparse Fine-Block Recall

- **Status:** Accepted
- **Date:** 2026-12-09
- **Scope:** `PhotonConfig`, `RFRT` v2 binary schema (`FLAG_HAS_LIGHTNING_INDEXER` + Section B3 `IndexerHeader`), CPU Oracle (`forward`), CPU/Metal cached generation (`HierGen`, `HierGenMeta`, `RecGen`), Apple Silicon Metal inference & training/conversion (`metal4.0` & `metal4.1`), `refract` & `refract-convert` CLIs.
- **Frozen Baseline Guarantee:** Canonical ACL 2026 PHOTON (`W = 0, loops = 1, mtp = 0, kv_quant = f32, sparse_recall_top_k = 0, lightning_indexer_dim = 0`) and Rung 1–5 (`lightning_indexer_dim = 0`) remain 100% untouched.

---

## 1. Context and Motivation

Rung 5 (`ADR-0006`, `research/HILLCLIMB.md` §9) proved that `dec[1]` exploits recalled fine-grained historical blocks (`-0.311` PPL on full `val_ppl_512`, `-23.05` PPL on `val_ppl_512_no_coarse`), yet unguided stop-grad `enc[L]` head-averaged attention weights hit the ground-truth needle block on only **`3.13%` (`2/64`)** of held-out trials (`4.86%` token exact, `0.00%` full passcode exact at `distance = 303..406 >> W = 128`).

Rung 6 replaces stop-grad `enc[L]` attention routing with a lightweight, trainable **DeepSeek-V3.2 DSA (`arXiv:2512.02556`) style Lightning Indexer** (`< 0.1%` parameter overhead) directly supervised via exact needle block cross-entropy on copy windows and dense teacher block-aggregated attention KL on prose windows.

---

## 2. Exact Mathematical Contract

Let $B = C_{\le L} = \prod_{l=1}^L C_l$ be the meta-context stride, $W = \text{local\_swa\_window} > 0$, $K_{\text{blk}} = \text{sparse\_recall\_top\_k} \in [0, 64]$, $D_{\text{idx}} = \text{lightning\_indexer\_dim} \in [0, 1024]$, and $H_{\text{idx}} = \text{lightning\_indexer\_heads} \in [0, 64]$.

- **Disabled (`D_idx == 0`):** Require `H_idx == 0`. Routing falls back identically to Rung 5 `enc[L]` head-averaged attention weights (when `K_blk > 0`) or disabled (`K_blk == 0`). Zero extra parameters, memory, or dispatches.
- **Enabled (`D_idx > 0`):** Require `local_swa_window > 0`, `1 <= H_idx <= 64`, `D_idx % H_idx == 0`, and define $d_{h,\text{idx}} = D_{\text{idx}} / H_{\text{idx}}$ (recommended: $D_{\text{idx}} = 128, H_{\text{idx}} = 4 \Rightarrow d_{h,\text{idx}} = 32$).

### 2.1 Minimal Parameter Footprint (`core_decode_group`, Always Resident FP32)

Adds exactly **3 tiny FP32 tensors** in `core_decode_group` (`WeightGroup.decoder_and_head`, preserved across `RecGen` lower-encoder release and kept exact FP32 under `--quant i8` / `i8-nax16`):
- `indexer.w_q`: `[D_idx, D_L]` (`128 × 576 = 73,728` params for `SmolPHOTON-135M`)
- `indexer.w_k`: `[D_idx, D_L]` (`128 × 576 = 73,728` params)
- `indexer.w_head`: `[H_idx]` (`4` scalars, initialized to `1.0 / H_idx`)

Total overhead for `SmolPHOTON-135M`: **`147,460` params (`+0.089%` of `165.5M`, `+590 KiB` FP32)**.

### 2.2 Strictly Causal, SWA-Excluded Routing Score & Zero Needle-Key Blind Spot

Let $X_m^{(L)} \in \mathbb{R}^{D_L}$ be the post-`final_norm` output of `enc[L]` for completed meta-context $m$ ($0 \le m < M_L$, depending strictly on tokens $0 \dots (m + 1) B - 1$):

1. **Key Projection & Tiny $O(T / B)$ Cache:** For every completed meta-context $m$, compute and cache
   $$k_m = W_k X_m^{(L)} \in \mathbb{R}^{H_{\text{idx}} \times d_{h,\text{idx}}}$$
   in `indexer_k` (`D_idx * sizeof(f32) = 512 B` per meta-context = `256 KiB` at `8K` context, `4 MiB` at `128K` context).
2. **Query Projection (Zero Needle-Key Blind Spot):** At meta-context boundary $g \ge 1$ (covering upcoming tokens $p \in [g B, (g + 1) B - 1]$), project
   $$q_g = W_q X_{g - 1}^{(L)} \in \mathbb{R}^{H_{\text{idx}} \times d_{h,\text{idx}}}$$
   - **Strict Causality:** $X_{g - 1}^{(L)}$ depends solely on tokens $0 \dots g B - 1 < p$, preserving exact `0.0` future-token invariance.
   - **Zero Needle-Key Blind Spot:** In `--needle-eval` (`buildNeedleTrials`), the query prompt places the queried key tag `>= 19` tokens (`> B = 16`) before `answer_start`, ensuring the key tag is strictly `< g B` and causally encoded in $X_{g - 1}^{(L)}$ across all 16 meta-context phase offsets (`answer_start % 16`).
3. **ReLU-Weighted Multi-Head Score (SWA-Excluded):** Over strictly eligible past blocks $0 \le m < E(g) = \text{eligibleRecallBlockCount}(g, B, W)$ (guaranteeing every recalled token has $\text{orig\_pos} < p - W$ and zero duplication with `swa_kv`):
   $$I_{g, m} = \sum_{h=0}^{H_{\text{idx}} - 1} w_{\text{head}}[h] \cdot \operatorname{ReLU}\!\left(\frac{\langle q_{g, h}, k_{m, h} \rangle}{\sqrt{d_{h,\text{idx}}}}\right)$$
4. **Deterministic Top-$K_{\text{blk}}$ Selection & Materialization:** Pass $I_g[0 \dots E(g) - 1]$ into ADR-0006's exact `selectTopKRecallBlocks` (tie-break lowest index $m$, sorted ascending), reusing the exact `O(1)` `recall_kv` materialization and 3-region `dec[1]` split-attention with `0` lower-encoder decode dispatches.

### 2.3 Direct Training Supervision (`MetalDistillEngine`)

For every meta-context $g$ with eligible block count $E = E(g) \ge 2$ (and $E \ge 1$ for exact needle supervision when $E > m_{\text{needle}}$), form $p_\theta(m \mid g) = \operatorname{softmax}_m(I_{g, m} / \tau_{\text{idx}})$ over $m \in \{0, \dots, E - 1\}$:
- **Needle / Copy Windows (`L_idx_needle`):** At answer meta-context(s) $g \in [\lfloor \text{answer\_start}/B \rfloor, \lfloor (\text{answer\_start} + \text{answer\_len} - 1)/B \rfloor]$, let the ground-truth needle blocks be $[m_{\text{start}}, m_{\text{end}}]$ with uniform target $p^*(m) = \frac{1}{m_{\text{end}} - m_{\text{start}} + 1}$ on $[m_{\text{start}}, m_{\text{end}}]$ and $0$ elsewhere. Apply exact cross-entropy:
  $$\mathcal{L}_{\text{idx,needle}}(g) = -\sum_{m=0}^{E-1} p^*(m) \log p_\theta(m \mid g)$$
- **Prose Windows (`L_idx_prose`):** Distill $p_\theta(\cdot \mid g)$ via KL divergence against the dense `SmolLM2` teacher's block-aggregated causal attention distribution $P_{\text{teacher}}(m \mid g)$ averaged over mid-to-late teacher layers (layers $\{15, 18, 22, 29\}$ for 30-layer `SmolLM2-135M`) and renormalized over eligible past blocks $0 \le m < E(g)$:
  $$\mathcal{L}_{\text{idx,prose}}(g) = \sum_{m=0}^{E-1} P_{\text{teacher}}(m \mid g) \log \frac{P_{\text{teacher}}(m \mid g)}{p_\theta(m \mid g)}$$
- **Analytic Gradients:** Exact gradients flow analytically from $\mathcal{L}_{\text{idx}}$ into `indexer.w_q`, `indexer.w_k`, `indexer.w_head`, AND into $X^{(L)}$ (verified via central finite differences $\le 10^{-3}$), while discrete top-$K_{\text{blk}}$ selection into `dec[1]` retains stop-grad and full `dec[1]` 3-region recall gradients.

---

## 3. `RFRT` v2 Binary Schema Extension (`FLAG_HAS_LIGHTNING_INDEXER`)

- Section A `flags`: `FLAG_HAS_LIGHTNING_INDEXER: u32 = 1 << 6` (`0x0000_0040`), allowed in `FORMAT_VERSION_V2` only (`FORMAT_VERSION_V1` rejects with `error.UnsupportedFlags`).
- Section B3 optional **8-byte `IndexerHeader`**, present immediately after Section B (and Section B2 `VisionHeader` if `FLAG_HAS_VISION_TOWER` is set) iff `FLAG_HAS_LIGHTNING_INDEXER` is set:
  - `+0..+2`: `lightning_indexer_dim: u16` (little-endian, `1 ..= 1024`)
  - `+2..+4`: `lightning_indexer_heads: u16` (little-endian, `1 ..= 64`, divides `lightning_indexer_dim`)
  - `+4..+8`: `reserved: [4]u8` (MUST be all `0x00`, else `error.NonZeroPadding`)
- `meta_size == 40 + 40 * L + (96 if FLAG_HAS_VISION_TOWER else 0) + (8 if FLAG_HAS_LIGHTNING_INDEXER else 0)`.
- Strict anti-spoofing:
  - `FLAG_HAS_LIGHTNING_INDEXER` set with `D_idx == 0` or `H_idx == 0` -> `error.UnsupportedFlags`.
  - `FLAG_HAS_LIGHTNING_INDEXER` set with `D_idx % H_idx != 0`, `D_idx > 1024`, `H_idx > 64`, or `local_swa_window == 0` -> `error.InvalidHierarchyConfig`.
  - `FLAG_HAS_LIGHTNING_INDEXER` clear with any `indexer.*` tensor -> `error.UnexpectedTensor`; set with missing `indexer.*` tensor -> `error.MissingTensor`.
- Canonical tensors (in `core_decode_group` / `WeightGroup.decoder_and_head`, emitted right after `mtp.head.*` and before per-level tensors):
  1. `indexer.w_q`: `[D_idx, D_L]`
  2. `indexer.w_k`: `[D_idx, D_L]`
  3. `indexer.w_head`: `[H_idx]`

---

## 4. Verification & Empirical Falsifiability Contract

1. **Strict Causality:** Perturbing future token $t[p + 1]$ produces exact `0.0` diff on `logits[0..p]` on CPU and Metal.
2. **SWA Exclusion & Memory:** Every routed block satisfies $(m + 1) B \le g B - W$; `indexer_k` is $O(T / B)$ (`512 B`/meta-context) and `recall_kv` stays $O(1)$ (`672 KiB` for `K=4`).
3. **CPU & Metal Parity:** CPU cached-vs-uncached ($\le 10^{-5}$), CPU-vs-Metal (`HierGen`/`RecGen`/`.f32`/`.i8_row`/`.i8_row_f16`/`--kv-quant i8`/lower-release, $\le 10^{-4}$), `0` lower-encoder decode dispatches, `live_buffer_count == 0`.
4. **RFRT v2 Anti-Spoofing + Gradient Parity + Synthetic Routing Convergence:** Finite-difference gradient check ($\le 10^{-3}$) across `indexer.w_q`, `indexer.w_k`, `indexer.w_head`, and `enc[L]`; synthetic needle-routing test driving `routing_hit` to `100%`.
5. **Live Apple M5 Max A/B Experiment (`research/HILLCLIMB.md` §11):** Resume from Rung 5 champion `smolphoton-135m-rung5-ctrl-k0.rfrt`, train `+6.13M` tok (`T=512, B=16`, `90%` prose + `10%` copy mix, `seed=6042`, `K=4, D_idx=128, H_idx=4`), compare `routing_hit`, `needle_nll`, `tok_exact`, `full_exact`, `val_ppl_512`, `val_ppl_64`, `RecGen` drift, and live CLI `tok/s`, and record an honest **KEEP** or **DROP (opt-in)** verdict.
