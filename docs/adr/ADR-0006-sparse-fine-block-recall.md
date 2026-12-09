# ADR-0006: `enc[L]`-Indexed Sparse Fine-Block Recall in `dec[1]` (3-Branch NSA Isomorphism)

- **Status:** Superseded / Pruned from runtime — unguided `enc[L]`-attention routing removed; Lightning-Indexer-routed sparse fine-block recall retained in [ADR-0007](ADR-0007-lightning-indexer.md) (see git history & `research/HILLCLIMB.md`)
- **Date:** 2026-12-08
- **Scope:** `PhotonConfig`, `RFRT` v2 binary schema (`FLAG_HAS_SPARSE_RECALL`), CPU Oracle (`forward`), CPU/Metal cached generation (`HierGen`, `HierGenMeta`, `RecGen`), Apple Silicon Metal inference & training/conversion (`metal4.0` & `metal4.1`), `refract` & `refract-convert` CLIs.
- **Frozen Baseline Guarantee:** Canonical ACL 2026 PHOTON (`W = 0, loops = 1, mtp = 0, kv_quant = f32, sparse_recall_top_k = 0`) and Rung 1–4 (`sparse_recall_top_k = 0`) remain 100% untouched.

---

## 1. Context and Motivation

Rung 1–2 (`ADR-0002`, `ADR-0003`) established a two-branch attention design in `dec[1]`:
- **Branch 1 (Compressed Coarse Context):** Ephemeral converter prefix $U_k^{(1)}[0 \dots R_1 - 1]$ driven by the top coarse encoder `enc[L]` ($O(T / B)$ global KV, compressed by $B = C_{\le L} = 16\times$ and INT8-quantizable to $3.76\times$ smaller).
- **Branch 3 (Exact Local Sliding Window):** Persistent $O(1)$ SWA token ring `swa_kv` ($W + 1$ slots, exact local syntax and copy within $W = 128$ tokens).

This already matches two of the three branches of Native Sparse Attention (NSA), but leaves a structural gap for **exact verbatim recall strictly beyond $W = 128$** (e.g., unseen alphanumeric IDs, passcodes, variable names, or citations appearing $256\text{–}450$ tokens earlier): the $16\times$-compressed `enc[L]` latent bottleneck carries global semantics (`+112%` coarse-prefix PPL gain on WikiText-2), not lossless byte-level token identity.

Rung 5 closes this gap with **zero extra weight parameters (`0` bytes added to checkpoint weights)**: `enc[L]`'s existing top-layer causal attention weights act as a parameter-free router selecting the top-$K_{\text{blk}}$ non-overlapping historical meta-contexts, whose raw tokens are materialized on demand into a tiny ephemeral $O(1)$ `recall_kv` buffer inside `dec[1]`.

---

## 2. Exact Mathematical Contract

Let $B = C_{\le L} = \prod_{l=1}^L C_l$ be the meta-context stride, $W = \text{local\_swa\_window} > 0$, and $K_{\text{blk}} = \text{sparse\_recall\_top\_k} \in [0, 64]$.

- **Disabled (`K_blk == 0`):** Every code path, kernel dispatch, memory allocation, and checkpoint byte is 100% unchanged.
- **Precondition:** `K_blk > 0` requires `W > 0` (3-region split-attention extends `dec[1]` SWA).

### 2.1 Strictly Causal Routing via `enc[L]` Top-Layer Attention Weights

For any token position $p$ ($0 \le p \le T - 2$ in uncached `forward`; `p = tokens_ingested` before increment in decode), let its owning meta-context be $g = \lfloor p / B \rfloor$:

1. **Boundary Query:** If $g = 0$ or $g \cdot B \le W$, no historical meta-context lies strictly outside the SWA window, so the selected block set is empty ($n_{\text{sel}}(g) = 0$, $N_{\text{recall}}(g) = 0$).
2. **Head-Averaged Attention Score:** When $g \ge 1$ and $g \cdot B > W$, `enc[L]` has already processed coarse chunks $0 \dots g - 1$ (using strictly tokens $0 \dots g \cdot B - 1$). From the final layer of `enc[L]` (and final loop pass if `top_encoder_loops > 1`), take the exact causal softmax attention probabilities $A_{\text{last}}[h, q = g - 1, m]$ for $0 \le m < g$, and average across all $n_h$ query heads:
   $$\text{score}_g[m] = \frac{1}{n_h} \sum_{h=0}^{n_h - 1} A_{\text{last}}[h, g - 1, m]$$
3. **SWA Exclusion Mask (Zero Branch 2 / Branch 3 Duplication):**
   Meta-context $m$ spans raw tokens $[m \cdot B, (m + 1) \cdot B - 1]$. Mask out every $m$ overlapping the active SWA window $[\max(0, g \cdot B - W), g \cdot B - 1]$. The exact eligible range is:
   $$0 \le m < m_{\text{elig}}(g), \qquad m_{\text{elig}}(g) = \begin{cases} 0 & \text{if } g \cdot B \le W \\ \lfloor (g \cdot B - W) / B \rfloor & \text{if } g \cdot B > W \end{cases}$$
   Because every token $p \in [g \cdot B, (g + 1) \cdot B - 1]$ satisfies $p - W \ge g \cdot B - W \ge (m + 1) \cdot B$, **every** recalled token has $\text{orig\_pos} < p - W$, guaranteeing strict causality AND zero duplication with `swa_kv` across the entire meta-context $g$.
4. **Deterministic Top-$K_{\text{blk}}$ Selection:**
   Select $n_{\text{sel}}(g) = \min(K_{\text{blk}}, m_{\text{elig}}(g))$ distinct indices from $0 \dots m_{\text{elig}}(g) - 1$ maximizing $\text{score}_g[m]$, breaking ties by lowest index $m$, then sort the selected indices ascending ($m_0 < m_1 < \dots < m_{n_{\text{sel}} - 1}$) for chronological order and cache locality.

### 2.2 On-Demand Per-Block Causal Materialization in `dec[1]`

- Sessions retain **only** raw `u32` `history_tokens` ($4\text{ B/tok} = 512\text{ KiB}$ at $128\text{K}$ context; zero full-context dense KV).
- For each selected historical meta-context $m \in \{m_0, \dots, m_{n_{\text{sel}} - 1}\}$, gather its $B$ raw token IDs `history_tokens[m*B .. (m+1)*B]` with exact original global RoPE positions $\text{orig\_pos}(m, b) = m \cdot B + b + R_1$ ($0 \le b < B$).
- Run ONE batched `dec[1]` forward pass over the $n_{\text{sel}}$ independent $B$-token blocks ($N_{\text{recall}} = n_{\text{sel}} \cdot B \le K_{\text{blk}} \cdot B$ rows, hitting M5 NAX `W8A32`/`W8A16` at decode boundaries):
  - Each block runs **independent per-block causal self-attention** ($0 \le b' \le b < B$) with RoPE $m \cdot B + b + R_1$ through layers $0 \dots N_{\text{dec}} - 1$, capturing rotated $(K_l, V_l)$ at every layer $l$ into the tiny ephemeral $O(1)$ `recall_kv` buffer (`[N_dec, K_blk * B, n_kv_heads, head_dim]`).
  - Layer $N_{\text{dec}} - 1$ computes only `attn_norm -> W_k, W_v -> RoPE(K)` (its self-attention/FFN output is unused).
  - **Zero cross-block contamination:** Block $m$'s materialized $(K_l, V_l)$ depends solely on block $m$'s $B$ tokens and index $m$, giving exact reproducibility between batched training (materializing all unique eligible blocks $0 \dots m_{\text{elig}}$ once per sequence) and incremental inference (materializing only the $n_{\text{sel}} \le K_{\text{blk}}$ selected blocks lazily at meta-context boundaries).

### 2.3 3-Region Split-Attention in `dec[1]`

Every token query $Q_{\text{tok}}[p]$ (RoPE $p + R_1$, chunk $k = \lfloor p / C_1 \rfloor$, meta-context $g = \lfloor p / B \rfloor$) attends causally to **3 disjoint regions** in one fused softmax:
1. **Region 1 (Ephemeral Coarse Prefix):** `dec_kv[0][0 .. R_1 - 1]` ($R_1$ slots, RoPE $k \cdot C_1 + r$).
2. **Region 2 (Ephemeral Recalled Fine Blocks):** `recall_kv[0 .. N_recall(g) - 1]` ($N_{\text{recall}}(g) \le K_{\text{blk}} \cdot B$ slots, RoPE $\text{orig\_pos} + R_1$, strictly $< p - W$).
3. **Region 3 (Persistent $O(1)$ SWA Ring):** `swa_kv[max(0, p - W) .. p]` ($\le W + 1$ slots, RoPE $q + R_1$).

When $N_{\text{recall}}(g) = 0$, the softmax reduces identically to ADR-0002's 2-region SWA attention.

### 2.4 Training Gradients

In Metal training (`MetalDistillEngine`), discrete top-$K_{\text{blk}}$ index selection uses stop-grad, while exact analytic gradients flow through the 3-region softmax into $Q_{\text{tok}}$, $K_{\text{pref}}, V_{\text{pref}}$, $K_{\text{swa}}, V_{\text{swa}}$, AND fully attached $K_{\text{recall}}, V_{\text{recall}}$ back through the batched per-block materializer into `dec[1]` weights and `dec_embed` (verified via central finite differences $\le 10^{-3}$).

---

## 3. Memory Accounting & `RecGen` Dual Release

For `dec[1]` (`core_decode_group`), `recall_kv` has strictly $O(1)$ allocated size regardless of sequence length:

```text
recall_kv_allocated_bytes = dec_layers[0] * 2 * (K_blk * B) * n_kv_heads[0] * head_dim[0] * sizeof(f32)
history_tokens_bytes      = 4 * tokens_ingested  (O(T) raw u32 IDs only; 512 KiB at 128K ctx)
```

For `SmolPHOTON-135M` (`dec_layers[0] = 7`, `n_kv_heads = 3`, `head_dim = 64`, `B = 16`, `f32`):
- `K_blk = 2` (`32` recalled tokens): `344,064 B` (`336 KiB`).
- `K_blk = 4` (`64` recalled tokens): `688,128 B` (`672 KiB`).
- Extra weight parameters: **`0` bytes**.
- **`RecGen` Dual Release:** Materialization uses strictly `enc[L]` scores + `dec_embed` + `dec[1]` (`core_decode_group`) + raw `u32` `history_tokens` -> **`0` lower-encoder dispatches**, **`0` vision dispatches**, 100% compatible with `--kv-quant i8` and physical release.
- **Lazy 1-CB Decode:** At a meta-context boundary rollover, CPU selects `pending_recall_blocks` from the tiny `< 4 KiB` shared `enc[L]` score readback and sets `recall_kv_dirty = true`; materialization runs at the start of the next decode step's single `CommandBuffer` (`max_command_buffers_per_step == 1`).

---

## 4. `RFRT` v2 Binary Schema Extension & Runtime Override

- **Zero-Retrain Runtime Flag:** `--sparse-recall-k <K>` on `refract generate` and `refract parity` overrides `sparse_recall_top_k` at runtime on any validated `RFRT` v2 SWA checkpoint (`W > 0`) without modifying checkpoint bytes.
- **Optional Header Persistence (`RFRT` v2):**
  - Section A `flags`: `FLAG_HAS_SPARSE_RECALL: u32 = 1 << 5` (`0x0000_0020`), allowed in `FORMAT_VERSION_V2` only (`FORMAT_VERSION_V1` rejects with `error.UnsupportedFlags`).
  - Section B `LevelMeta[0]` (level 1 / `dec[1]`): naturally 2-byte aligned reserved bytes `rec[38..40]` (file offset `206..208`) store `sparse_recall_top_k: u16` (little-endian, `0 <= K <= 64`). Byte `rec[37]` of `LevelMeta[0]` and bytes `rec[37..40]` of `LevelMeta[1..L-1]` remain strictly `0x00`.
  - **Strict Anti-Spoofing Coupling:**
    - `FLAG_HAS_SPARSE_RECALL` set with `sparse_recall_top_k == 0` -> `error.UnsupportedFlags`.
    - `FLAG_HAS_SPARSE_RECALL` clear with `sparse_recall_top_k != 0` -> `error.InvalidMetadata`.
    - `sparse_recall_top_k > 64` or (`sparse_recall_top_k > 0` with `local_swa_window == 0`) -> `error.InvalidHierarchyConfig`.

---

## 5. Verification & Empirical Falsifiability Contract

1. **Strict Causality:** Perturbing future token $t[p + 1]$ produces exact `0.0` diff on `logits[0..p]`.
2. **Distant Needle-Sensitivity Proof:** Perturbing a token inside a selected distant block at $\text{pos} < p - W - 32$ (strictly outside SWA) changes `dec[1]` logits when `sparse_recall_top_k > 0`, while `sparse_recall_top_k == 0` (with fixed coarse prefix) produces exact `0.0` diff.
3. **CPU & Metal Parity:** CPU cached-vs-uncached ($\le 10^{-5}$), CPU-vs-Metal (`HierGen` & `RecGen`, `.f32`, `.i8_row`, `.i8_row_f16`, `--kv-quant i8`, $\le 10^{-4}$), `0` lower-encoder dispatches, physical release, `live_buffer_count == 0`.
4. **RFRT v2 Round-Trip & Anti-Spoofing + Training Gradient Parity:** Finite-diff ($\le 10^{-3}$) and CPU-vs-Metal gradient parity ($\le 10^{-4}$).
5. **Zero-Retrain + Matched-Token A/B (`research/HILLCLIMB.md` §9):** Evaluate both zero-retrain and matched-token (`+6.13M` tok, `90%` WT2/FineWeb-Edu + `10%` synthetic long-range verbatim copy) `sparse_k = 0` vs `sparse_k = 4` on `val_ppl_512` and 64-trial held-out `--needle-eval` (`distance = 256..400 >> W = 128`) and record an honest **KEEP** or **DROP (opt-in)** verdict.
