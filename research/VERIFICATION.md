# Independent Verification & Behavioural Audit Brief (Sanitized)

- **Task ID:** `G0-VERIFY`
- **Owner:** `photon-verify` (Clean-Room Specification & Verification Auditor)
- **Audit Date:** `2026-12-08`
- **Sanitization Guarantee:** This document contains **zero** copied code, distinctive comments, internal identifiers, or translated implementation fragments from unofficial PHOTON repositories (V1–V4). All findings are expressed strictly as abstract mathematical properties, architectural failure modes, license gates, and black-box behavioural test specifications for independent cross-checking against `docs/PHOTON_SPEC.md` and Mandate §12.

---

## 1. License & Availability Audit Summary (V1–V4)

Full metadata, URLs, and command logs are recorded in [sources_verification.md](sources_verification.md) and [EXPOSURE_LOG.md](EXPOSURE_LOG.md).

| Source | Pinned SHA / Revision | Availability (2026-12-08) | Verified License | Audit Disposition |
|---|---|---|---|---|
| **V1** (`arumada-5u/verify-photon`) | `fdcd225a98d04b58d7f2802f790c1b44d7c84417` | Public, accessible | **MIT** (repo code only; excludes PHOTON paper rights) | Inspected design/test specs for behavioural verification; **no code reuse permitted** under Refract clean-room boundary. |
| **V2** (`Chiytako/photon-experiment`) | `971d080ac8f8fd6ec1ce27a79db28644a7e3e889` | Public, accessible | **None / Unspecified** (`license: null`, no `LICENSE` file → All Rights Reserved) | Public README failure-mode analysis & commit messages only; **zero source code inspected or permitted**. |
| **V3** (`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`) | `efd1df053737df94b5e3160e5e486eada078c938` | Public, accessible | **PHOTON Rebuilt Noncommercial No-Fee License 1.2** (custom restrictive; prohibits commercial/commercially-oriented use; sticky noncommercial derivative restriction; no patent grant) | **HARD STOP at license/README audit.** Zero source code inspected; **strictly prohibited** from code or weight incorporation. |
| **V4** (`Kiyo1130/Inkling2-mini-unlock-PHOTON`) | `c305031e8c39d60571055dec1a78128ebb2d6533` | Public, ungated (~35.29 GB container) | **None / Unspecified** on HF card (links to V3 noncommercial runtime & external quantized GGUF base model) | **Metadata/card/checksum audit only.** Zero weights downloaded; **prohibited** for Refract use; not evidence of official Fujitsu compatibility. |

**Licensing Decision Note:** No material licensing blocker prevents proceeding with clean-room Refract development from primary papers (P1–P4), provided V3/V4 remain strictly excluded and V2's lack of a license is respected.

---

## 2. High-Level Architectural Discrepancies & Failure Modes

Cross-referencing independent verification efforts reveals ten recurring mathematical ambiguities, specification traps, and implementation failure modes. **`gate-reviewer` must explicitly cross-check `docs/PHOTON_SPEC.md` against every item below before Gate G0 closes.**

### FM-01 — Divergent Interpretations of Local Decoder Conditioning Within a Chunk (HIGHEST PRIORITY SPEC CHECK)
Independent reproductions split into two mathematically incompatible interpretations of the local decoder $D^{(l)}$:
1. **Shifted Teacher-Forced / Autoregressive-Tail Local Decoding:** Within chunk $g$ of length $C_l$, the local decoder attends causally over $[U^{(l)}_{g-1};\, \text{shifted child states}_{<j}]$ (length $R_l + C_l - 1$). During training, shifted ground-truth lower-level states are supplied in parallel; during inference, previously produced lower-level states (including embeddings of sampled tokens at $l = 0$) feed back into the within-chunk autoregressive tail.
2. **Pure Self-Recursive Latent Unrolling (Intra-Meta-Context Conditional Independence):** Within each chunk, the local decoder recurses strictly on its own prior latent outputs $\hat{X}^{(l-1)}_{g,<j}$ without feeding back ground-truth states during training or sampled token embeddings during inference. Under this reading, all $\prod_{l=1}^L C_l$ tokens within one meta-context are conditionally independent given the coarsest history (zero gradient from token $j-1$ to position $j$ inside the same meta-context), permitting fully parallel token sampling inside a meta-context at a severe small-scale perplexity penalty (observed ~7× worse WikiText PPL vs. shifted teacher forcing at small scale, while eliminating train-vs-RecGen mismatch).

**Cross-check obligation for `docs/PHOTON_SPEC.md`:** Resolve definitively from P1 §2, Appendix A (causal mask $M_{R_l, j}$), Appendix B, and Appendix D parameter tables (specifically the presence and role of a separate decoder-side token embedding table) whether $D^{(l)}$ consumes shifted ground-truth/sampled token embeddings at $l=0$, shifted latent targets at $l>0$, or self-recursive latents only. Never leave this implicit.

### FM-02 — Dual Meaning of "HierGen" Across Paper Sections and Appendices
The published paper uses "HierGen" in two non-equivalent operational senses:
- **Eager / Teacher-Forced Encoder-Consistent Schedule (§2.3.3 / ACL App. C.3 / arXiv v2 App. B.3):** Re-encodes generated tokens at every lower chunk boundary ($C_1$, $C_1 C_2$, …) and refreshes lower-level conditioning so that every step reproduces the exact final-position conditional of a full uncached teacher-forced forward pass.
- **Formal Meta-Context Schedule (ACL App. B.2 Def. B.2 / arXiv v2 App. A.2 Def. A.2):** Holds the top-level state fixed across an entire meta-context ($\prod_{l=1}^L C_l$ tokens), decodes all lower levels through the exact same top-down stack as RecGen, and re-encodes the generated tokens bottom-up only at the meta-context boundary to form the next top-level input.

**Failure mode:** Conflating the two schedules causes broken parity tests and misattributes RecGen drift. Under a meta-context-aligned prompt, Formal HierGen and RecGen must produce identical logits across the entire first generated meta-context and can diverge only after the top-level update and its strict right-shift delay; Eager Teacher-Forced HierGen can diverge from RecGen as soon as the first level-1 chunk ($C_1$ tokens) completes.

### FM-03 — Broken Top-Down Reconstruction Chaining (Conflating $X^{(l)}$ and $\hat{X}^{(l)}$)
A classic implementation error feeds encoder contextual states $X^{(l)}$ directly into intermediate-level converters ($l < L$) rather than chaining decoder reconstructions $\hat{X}^{(0)} = D^{(1)} \circ \dots \circ D^{(L)}(X^{(L)})$, where only the coarsest level $L$ reads $X^{(L)}$.
- **Consequences:** (a) When $\alpha = 0$, token cross-entropy gradients vanish into upper encoder levels if intermediate converters bypass higher decoders; (b) training-time conditioning diverges drastically from RecGen's recursive inference path, causing severe RecGen perplexity collapse.

### FM-04 — Causal Leakage & Logit Alignment Off-by-One Traps
Five specific causality / indexing bugs recur in hierarchical autoregressive models:
1. **Converter shift failure:** Conditioning chunk $g$ on parent $g$ instead of strictly previous parent $g - 1$ leaks every future token in chunk $g$.
2. **Within-chunk self-state leakage:** Allowing decoder slot $j$ to attend to target state $j$ on the causal diagonal (a state absent during generation) instead of strictly preceding slots $< j$.
3. **Cross-level boundary leakage:** Off-by-one chunk indexing leaking information across $C_1$ or $\prod C_l$ boundaries into earlier positions.
4. **Internal reconstruction vs. next-token logit misalignment:** Internal reconstruction $\hat{X}^{(0)}[t]$ predicts token $t$ from tokens $< t$, whereas standard autoregressive LM logits at index $t$ predict token $t+1$ from tokens $\le t$. Failing to align the shift (especially at the final position $T-1$, which corresponds to the first step of the next chunk/slot) introduces silent off-by-one NLL/PPL and generation errors.
5. **Left-padding phase shift:** Left-padding ragged batches shifts every chunk boundary modulo $C_l$, corrupting hierarchical alignment. Only unpadded or properly masked right-padded inputs preserve chunk phase.

### FM-05 — Skipping Contextual Encoder $F^{(l)}$ During Incremental Coarse Updates
Advancing any encoder level $l$ at a chunk boundary during cached HierGen or RecGen requires **two** sequential steps:
1. Chunk aggregation: $A^{(l)}_{g+1} = C^{(l)}(\text{completed child chunk})$.
2. Causal contextualization: $(X^{(l)}_{g+1}, \text{KV}^{(l)}_{\le g+1}) = \text{Step}_{F^{(l)}}(A^{(l)}_{g+1}, \text{KV}^{(l)}_{\le g})$.

**Failure mode:** Appending raw chunker output $A^{(l)}_{g+1}$ directly into the latent stream without stepping $F^{(l)}$ discards long-range cross-chunk context and breaks cached/uncached parity.

### FM-06 — Zero-Initialized Start Latents Triggering RMSNorm Backward Explosion
Chunk $g = 0$ at every boundary requires a start latent to replace the non-existent parent $g = -1$.
- **Failure mode:** Initializing start latents to exact all-zeros creates exact-zero activation paths into RMSNorm blocks; backpropagating through top-down recursion can produce `inf`/`NaN` gradients on step 0.
- **Mitigation:** Initialize start latents with small non-zero values (e.g., $\mathcal{N}(0, 0.02)$), verify finite forward/backward numerics on step 0, and account for these $L \cdot d$ parameters explicitly when auditing parameter totals against paper tables (which omit start-latent rows).

### FM-07 — Asymmetric Token Dimensions, Parameter Table Composition & Table 18 (1.2B) Discrepancy
Auditing per-module parameter arithmetic across ACL Tables 16/17/18 (arXiv v2 Tables 10/11/12) exposes five subtle schema traps:
1. **Token-level-only asymmetry:** Encoder token embeddings use $d_{\text{enc},0} = d / C_1$ (416 / 448 / 480 for 600M / 900M / 1.2B), whereas latent levels $l \ge 1$ and the token decoder use core width $d$ (1664 / 1792 / 1920). Latent levels $l \ge 1$ must have identical encoder and decoder dimensions so $X^{(l)}$ and $\hat{X}^{(l)}$ share one vector space for chaining, $\mathcal{L}_{\text{rec}}$, and RecGen substitution.
2. **Head-divisibility validation trap:** $d_{\text{enc},0}$ is NOT required to be even-per-head or divisible by $n_{\text{heads}}$ (e.g., $416 / 32 = 13$, odd; $480 / 32 = 15$, odd) because no self-attention runs at $d_{\text{enc},0}$ — attention runs only at $d$ (head dimensions 52 / 56 / 60, all even for RoPE). Applying a blanket head-divisibility check to level 0 falsely rejects published configs.
3. **Asymmetric chunkers & separate decoder embedding table:** Level-1 chunking has no parameter row (parameter-free concatenation $C_1 \cdot d_{\text{enc},0} = d$). Level-2 chunker counts (`11,083,904` / `12,854,016` / `14,755,200`) equal $4d + 4d^2 + d$ (consistent with pre-RMSNorm on concatenated inputs plus a biased linear projection $4d \to d$, though counts alone cannot distinguish one $4d$-wide norm from $C_2$ per-slot $d$-wide norms). Bridging $d_{\text{enc},0}$ to $d$ for the token decoder uses a dedicated `vocab_size × d` decoder token embedding table (distinct from both the encoder embedding and untied LM head); weight tying with the encoder embedding is structurally impossible under asymmetry.
4. **Converter prefix length $R_l = 2$ & Table 18 (1.2B) arithmetic check:** Across all three sizes, published converter counts (`5,541,120` / `6,426,112` / `7,376,640`) satisfy $d \cdot (2d) + 2d$ — uniquely implying $R_l = 2$ with a biased linear expansion $d \to 2d$ (equivalent to stride-$R_l$ transposed 1D convolution on a length-1 input). For 1.2B specifically, $1920 \times (2 \times 1920) + (2 \times 1920) = 7,376,640$ matches the Table 18 parameter count row directly, contradicting the printed `9728/2432` and `2432/2432` dimension text flagged in Mandate §7. `docs/PHOTON_SPEC.md` and `research/PAPER_DISCREPANCIES.md` must explicitly reconcile this discrepancy.
5. **Start-latent delta:** Model parameter totals exceed published table totals (`646,399,104` / `907,162,368` / `1,229,531,520`) by exactly the structurally required learnable start latents ($L \cdot d$, i.e., $2d$ for $L=2$).

### FM-08 — Partial-Chunk Rollover, Zero-Chunk Guards & Boundary Rollovers
Non-divisible sequence lengths ($T \bmod \prod C_l \ne 0$) expose common runtime crashes and silent divergence:
- **Full-chunks-only encoding:** Only complete chunks ($\lfloor M_{l-1} / C_l \rfloor$) emit parent latents; trailing partial chunks are decoded using the last full parent's converter prefix without zero-padding synthetic parent latents.
- **Short-sequence / zero-meta-context guards:** Inputs shorter than $\prod C_l$ yield 0 full meta-contexts; evaluation loops and KV-cache memory/TPM formulas must guard against zero denominators and empty loop ranges rather than crashing or emitting `NaN`.
- **Trailing partial meta-contexts in KV accounting:** In meta-context-granular generation, a trailing incomplete meta-context does not advance upper encoder KV caches; memory reporting must count actually appended KV entries, not raw output tokens.
- **Length-1 training vs. inference:** Length-1 inputs are valid for inference prefill (using start latents) but invalid for shifted next-token training loss (zero targets) and must fail explicitly in training mode.

### FM-09 — Training Objective, Evaluation Contamination & RecGen Drift Traps
- **Perplexity contamination ($\alpha > 0$):** Exponentiating total loss $\mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$ inflates reported PPL. Perplexity must always use token NLL alone.
- **Padding leakage into $\mathcal{L}_{\text{rec}}$:** Under right-padding, $\mathcal{L}_{\text{rec}}$ must average only over fully valid chunks ($g < \lfloor T_{\text{valid}} / \prod_{k \le l} C_k \rfloor$) so $\alpha > 0$ loss is pad-invariant.
- **Stop-gradient specification:** Whether encoder targets $X^{(l)}$ are detached in $\mathcal{L}_{\text{rec}}$ is not pinned by prose alone and must be specified explicitly in `docs/PHOTON_SPEC.md`.
- **RecGen acceptance metric & silent cache-growth leaks:** Theorem B.6 equivalence depends directly on top-bottleneck cosine fidelity ($\hat{X}^{(L-1)} \approx X^{(L-1)}$), not only aggregate $\mathcal{L}_{\text{rec}}$. Diagnostic trace recording must be strictly opt-in; retaining per-step bottleneck histories or lower-level encoder KV caches by default violates RecGen's $O(T / \prod C_l)$ memory bound.
- **Validation RNG contamination:** Sharing an RNG between training batch sampling and periodic validation causes identical seeds with different evaluation frequencies to follow different training trajectories.
- **Benchmark memory denominator mismatch:** Dividing throughput by peak allocator VRAM (including weights/activations) instead of per-sample KV/state bytes misstates TPM; conversely, ignoring bounded local buffers masks short-context state cost. Report growing per-level KV bytes, bounded buffer bytes, and measured peak/resident device memory separately.
- **Paper revision numbering drift:** ACL 2026 final renumbered appendices and tables relative to arXiv v2 (arXiv v2 App. A/B/C → ACL App. B/C/D; Tables 1/2/3/10–12 → Tables 2/4/6/16–18) and added separate experiments (scratch-trained 2048/4096/8192 recursive loss, encoder-only YaRN extrapolation, single-batch latency, and a changed-setup 2.4B Qwen3/RefinedWeb study). Specs and benchmarks must cite ACL 2026 numbers normatively and never conflate changed-setup extensions with the main 600M–1.2B Pile benchmark.

### FM-10 — Concurrent Batching Phase Mismatch & Checkpoint Schema Drift
- **Batching phase corruption:** Advancing requests with differing stream lengths, chunk phases, or KV layouts inside one shared hierarchical batch silently corrupts logits. Concurrent scheduling must either partition into exact-signature cohorts (matching mode, stream lengths, pending chunk phase, KV lengths, layout, dtype) or implement explicit per-row KV masks, per-row RoPE offsets, and row-selective rollover verified numerically against independent single-request execution.
- **Silent architecture-version loading:** Checkpoints saved under incompatible architecture variants (e.g., different decoder recursion semantics, symmetric vs. asymmetric token widths, or non-PHOTON flat Transformer weights) must fail loudly via strict schema/version and tensor-shape validation (Mandate §12).
- **Conversion caution (public V3/V4 metadata only):** Public metadata of unofficial GGUF-to-`.photon` sidecar conversion efforts reports quality degradation on converted models and degraded accuracy on long-document reading/comprehension tasks, reinforcing Mandate §14's separation of conversion research from native PHOTON baseline correctness.

---

## 3. Sanitized Behavioural Test Vector Specifications

These black-box behavioural test vectors map directly to Mandate §12 and should be cross-checked against `docs/PHOTON_SPEC.md` at Gate G0, then realized in Zig/Metal tests across Gates G1–G6.

### TV-01: Shape, Asymmetry & Per-Module Parameter Accounting
- **Inputs:**
  - Published configs: 600M ($d_{\text{enc},0}=416, d=1664, d_{\text{ffn}}=4096, n_{\text{layers}}=4$), 900M ($448, 1792, 4608, 5$), 1.2B ($480, 1920, 5120, 6$), all with $V=32000, L=2, C=(4,4), R=(2,2), n_{\text{heads}}=32$.
  - Tiny synthetic configs: $L=1$ with $C=(4)$; $L=2$ with $C=(4,4)$ and nonuniform $C=(3,2)$; $L=3$ with $C=(2,3,2)$; both symmetric and token-asymmetric ($d_{\text{enc},0} \cdot C_1 = d$, $d_{\text{enc},0} \bmod n_{\text{heads}} \ne 0$).
  - Invalid configs: latent-level encoder/decoder width mismatch ($l \ge 1$), weight tying enabled when $d_{\text{enc},0} \ne d_{\text{dec},0}$, parameter-free concat level with $C_1 \cdot d_{\text{enc},0} \ne d$, missing/extra/wrong-shape checkpoint tensors, mismatched schema version.
- **Invariants & Acceptance Criteria:**
  - Every table-listed module for 600M/900M/1.2B matches ACL Tables 16/17/18 exactly; full model total equals published table total plus exact start-latent count ($L \cdot d$).
  - Token-level-only asymmetry with non-head-divisible $d_{\text{enc},0}$ succeeds; all invalid configs and malformed checkpoints fail explicitly with structured errors.

### TV-02: Strict Causality & Anti-Leakage Perturbation Matrix
- **Inputs:** Tiny deterministic FP32 model ($L=2, C=(4,4)$ and $L=3, C=(2,3,2)$; symmetric and asymmetric). Base token sequences covering divisible ($T=64$) and indivisible lengths ($T \in \{7, 23, 50\}$). Perturb single token at positions $j$ spanning: chunk interior ($1, 3, 5$), level-1 boundaries ($4, 8$), level-2 meta-boundaries ($15, 16, 17, 31, 32, 33$), and trailing partial chunk ($T-2, T-1$).
- **Invariants & Acceptance Criteria:**
  - **No future/self leak:** Perturbing token $j$ leaves internal reconstructions $\hat{X}^{(0)}[\le j]$ and next-token logits $[< j]$ **bit-identical** (0.0 max absolute diff in deterministic FP32 CPU oracle).
  - **Positive causal reach:** Perturbing token $j$ MUST produce non-zero change in downstream positions $> j$ (including across chunk boundaries unreachable by local attention, proving converter parent propagation works).
  - **Module-level isolation:**
    - *Converter:* Perturbing parent latent $g$ leaves converter prefixes $[0 \dots g]$ bit-identical and changes prefix $[g+1]$.
    - *Local decoder:* Perturbing child input $t$ leaves reconstructions $[\le t]$ bit-identical and changes remaining later positions in the same chunk (for $t \bmod C_l < C_l - 1$ under shifted teacher forcing).

### TV-03: Local Isolation & Bounded Attention Span
- **Inputs:** Two sequences identical in chunk $g$ and sharing an identical fixed converter prefix $U^{(l)}_{g-1}$, but differing arbitrarily in all other chunks $g' \ne g$.
- **Invariants & Acceptance Criteria:**
  - Local decoder outputs for chunk $g$ are **bit-identical** across both inputs.
  - Maximum local attention window length at level $l$ never exceeds $R_l + C_l - 1$ for any sequence length $T \in \{16, 64, 512, 2048\}$.

### TV-04: Top-Down Chaining, Gradient Flow ($\alpha=0$) & Initialization Stability
- **Inputs:** Tiny trainable FP32 fixture with $\alpha = 0$, non-zero start-latent initialization (e.g., $\mathcal{N}(0, 0.02)$), and a control test with zero-initialized start latents if training is tested.
- **Invariants & Acceptance Criteria:**
  - With $\alpha = 0$, backward pass from token cross-entropy alone produces finite, non-zero gradients on coarsest encoder parameters $F^{(L)}$ and all converter/decoder stacks (detects broken non-recursive encoder shortcuts).
  - Forward activations and backward gradients are 100% finite (no `NaN`/`inf`) on step 0, including for sub-chunk sequences ($T < C_1$) and full sequences.

### TV-05: Within-Chunk Conditioning Contract Probe (Cross-Check Against Frozen Spec)
- **Inputs:** Tiny FP32 model, meta-context-aligned sequence of length $T = 2 \prod_{l=1}^L C_l$. Perturb token $t$ at position $j-1$ inside chunk $g$ (same meta-context) and inspect next-token logits / gradient at position $j$ inside the same chunk.
- **Invariants & Acceptance Criteria:**
  - Must match whichever contract `docs/PHOTON_SPEC.md` normatively specifies:
    - If **shifted teacher-forced / token-AR local decoder**: perturbation at $j-1$ MUST change logits at $j$ (within the same chunk), while preserving strict causality at $\le j-1$.
    - If **pure self-recursive latent unrolling**: perturbation at $j-1$ MUST produce **zero** change (bit-identical logits, zero gradient) at every position $j$ within the same meta-context, and only affect subsequent meta-contexts after the top-level update.

### TV-06: Hierarchical Boundaries & Partial-Chunk Suite
- **Inputs:** For $L=2, C=(4,4)$ (meta-context $16$) and nonuniform $C=(3,2)$ (meta-context $6$), test prompt/sequence lengths:
  - Empty / minimal: $T = 0$ (explicit policy check), $T = 1$.
  - Level-1 boundary: $C_1 - 1, C_1, C_1 + 1$.
  - Level-2 boundary: $C_1 C_2 - 1, C_1 C_2, C_1 C_2 + 1$.
  - General indivisible: $T \bmod C_1 \in \{1, \dots, C_1-1\}$ and $T \bmod C_1 = 0 \land T \bmod (C_1 C_2) \ne 0$.
- **Invariants & Acceptance Criteria:**
  - **Prefix truncation invariance:** Final-position next-token logits of truncated input $x_{0:T'}$ equal position $T'-1$ logits of full input $x_{0:T}$ ($T > T'$) within FP32 tolerance ($\le 10^{-5}$ in FP32, $\le 10^{-10}$ in FP64) across all boundary classes.
  - **Trailing zero-pad invariance:** Appending arbitrary tokens/zeros after $T'$ never changes outputs at positions $< T'$.
  - **Padding policy:** Left-padding is rejected explicitly; right-padding preserves real-position logits bit-identically and excludes pad-contaminated chunks from $\mathcal{L}_{\text{rec}}$.
  - **Length-1 guard:** $T=1$ succeeds for inference prefill and fails explicitly for shifted training loss.

### TV-07: HierGen Cached vs. Uncached Parity & Schedule Separation
- **Inputs:** Prompts spanning every boundary phase ($T \in \{1, 3, 4, 5, 15, 16, 17\}$ for $C=(4,4)$) plus $L \in \{1, 2, 3\}$, generating across multiple chunk and meta-context boundaries ($N_{\text{new}} \ge 2 \prod C_l + 3$), with greedy decoding and seeded sampling, plus mid-chunk EOS triggers.
- **Invariants & Acceptance Criteria:**
  - Cached HierGen reproduces uncached full-recompute reference logits at every step (within dtype tolerance) and produces identical greedy token sequences across all boundary crossings.
  - Instrumentation confirms exact expected encoder invocation counts per level (e.g., level-$l$ encoder steps increment by 1 strictly upon completing every $\prod_{k=1}^l C_k$ tokens under eager HierGen, or strictly at meta-context boundaries under formal HierGen) and confirms every coarse update executes both $C^{(l)}$ and $F^{(l)}$.
  - EOS mid-chunk/mid-meta-context freezes the finished sequence cleanly; reset/cancel leaves zero residual state.

### TV-08: RecGen Exact Consistency, First-Meta-Context Equivalence & Encoder-Free Invariant
- **Inputs:**
  - Case A ($L=1$): Arbitrary weights, any prompt length.
  - Case B ($L \ge 2$, meta-aligned prompt): Arbitrary weights, Formal HierGen vs. RecGen over 3 meta-contexts.
  - Case C ($L \ge 2$, exact-consistency synthetic fixture): Synthetic weights/projection constructed so $\hat{X}^{(L-1)} = X^{(L-1)}$ identically (Theorem B.6 condition satisfied).
  - Case D ($L \ge 2$, non-consistent / learned weights): Prompt + long horizon ($\ge 8$ meta-contexts).
- **Invariants & Acceptance Criteria:**
  - **Case A ($L=1$):** RecGen and HierGen logits and generated tokens are **bit-identical** at every step.
  - **Case B (meta-aligned prompt):** Formal HierGen and RecGen produce **bit-identical** logits throughout the entire first generated meta-context; divergence is permitted ONLY after the top-level update and its strict right-shift delay.
  - **Case C (exact consistency):** RecGen and Formal HierGen agree across all generated meta-contexts within numerical tolerance.
  - **Case D (non-consistent weights):** Divergence (top-bottleneck cosine distance, forced-trajectory NLL, stepwise logit KL) is measured and reported rather than hidden.
  - **Encoder-free & memory invariant (all cases):** Post-prefill instrumentation records **zero** lower-level encoder invocations ($F^{(1)}, \dots, F^{(L-1)}$) during normal RecGen decode; only coarsest-level KV grows (1 entry per $\prod_{l=1}^L C_l$ tokens); lower-level encoder residency can be released after prefill without affecting RecGen execution.

### TV-09: Loss, Perplexity & Reproducibility Hygiene
- **Inputs:** Tiny model evaluated with $\alpha = 0$ and $\alpha = 0.3$ on identical unpadded and right-padded batches; training runs with identical seed under two different validation cadences (`eval_every = 10` vs. `eval_every = 50`).
- **Invariants & Acceptance Criteria:**
  - Reported evaluation PPL is identical for $\alpha = 0$ vs. $\alpha = 0.3$ on identical weights (proves $\alpha \mathcal{L}_{\text{rec}}$ never contaminates PPL).
  - $\mathcal{L}_{\text{rec}}$ on right-padded batches equals $\mathcal{L}_{\text{rec}}$ on unpadded valid slices.
  - Training trajectories with identical seeds are invariant to validation cadence (separate eval RNG stream).

### TV-10: Concurrent Multi-Session Isolation & Memory Scaling Accounting
- **Inputs:** Concurrent staggered requests with differing prompt lengths (both aligned and ragged), differing max output lengths, per-request seeds/sampling parameters, mid-flight EOS completions, and explicit request cancellations.
- **Invariants & Acceptance Criteria:**
  - Every request's generated token sequence and stepwise logits match independent single-request execution within dtype tolerance (no cross-request contamination across cohort joins, compactions, EOS, or cancellations).
  - Memory telemetry reports per-level growing KV bytes, bounded local buffer bytes, and measured resident/peak device memory separately; RecGen growing bytes scale strictly as $O(T / \prod_{l=1}^L C_l)$ per request.
