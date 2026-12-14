# Analytical PHOTON Conversion (`exp/wsp`) — Experiment Specification & G0 Baseline

- **Branch:** `exp/wsp`
- **Source baseline commit:** `45411d9185639475f4484611fa91a935e4c2c718`
- **Date:** 2026-12-14
- **Constraint:** Strictly gradient-free (forward-only source measurements, analytical operator algebra, SVD/QR/Cholesky/ridge solves, deterministic evaluation-based selection). Zero backpropagation, AdamW, LoRA training, or student-logit distillation.

## 1. Hardware & Software Baseline (Gate G0)

Verified via `./zig-out/bin/refract probe`:
- **Device:** Apple M5 Max (`MTLGPUFamilyApple10`, `Metal3=true`, `Metal4=true`, `supports_bfloat16=true`)
- **Unified Memory:** `recommended_max_working_set = 107.52 GiB` (`115,448,725,504 B`), `max_buffer_length = 80.64 GiB`
- **Metal 4 probes:** `MTL4CommandQueue=true`, `MTL4Compiler=true`, `MTLTensor=true`, `MTLTensorAttachments=true`
- **Build:** `refract 0.4.0-experimental`, `metal4.0` (`macOS 26.0+`), Zig `0.17.1`
- **Self-test:** `PASS` (`vec_add_f32` max_abs_err=0, `dot_2stage_f32` abs_err=0, `private_blit` verified=true, 0 buffer leaks)

## 2. Immutable Source Checkpoints & Corpora

| Artifact | Local Path | Precision | Config Verified from `config.json` |
|---|---|---|---|
| **Qwen3.5-0.8B** | `zig-out/hf-cache/Qwen3.5-0.8B` | BF16 (1 shard, 1.75 GB) | 24L (18 GDN + 6 Full, 3:1), `D=1024`, `d_ff=3584`, `V=248320`, `8:2 GQA hd=256`, `rot=0.25 (64)`, `attn_output_gate=true`, `qk_norm=true`, `GDN(16/16, 128/128, ck=4)`, `tie_word_embeddings=true`, `+1` norm fold (except `linear_attn.norm.weight`) |
| **Qwen3.8-27B** | `zig-out/hf-cache/Qwen3.8-27B` | BF16 (18 shards, 55.59 GB) | 64L (48 GDN + 16 Full, 3:1), `D=5120`, `d_ff=17408`, `V=248320`, `24:4 GQA hd=256`, `rot=0.25 (64)`, `attn_output_gate=true`, `qk_norm=true`, `GDN(16/48, 128/128, ck=4)`, `tie_word_embeddings=false`, `+1` norm fold (except `linear_attn.norm.weight`) |
| **WikiText-2** | `zig-out/hf-cache/wikitext2` & `wikitext2-full` | Text JSON | Disjoint `train_*.json` (calibration/selection) and `val_*.json` (held-out eval) |

### G0 Live Verification Baseline
- `zig build test -Dtest-filter=wsp`: **PASS** (5/5 tests)
- `zig build test -Dtest-filter=HETERO`: **PASS**
- `zig build test -Dtest-filter=QWEN38-3`: **PASS** on live `Qwen3.5-0.8B` (`max_abs_diff = 2.146e-5` CPU FP64 vs Metal FP32, 16/16 greedy tokens match; `i8-nax16` decode 307.4 tok/s native vs 401.5 tok/s hybrid-photon).

## 3. Verified Architectural Conventions

1. **GDN State Orientation (`src/qwen38/gdn_cpu.zig`, `src/photon/ops.zig`):**
   - State per value head $h_v \in \{0,\dots,H_v-1\}$ (with $h_k = \lfloor h_v / (H_v / H_k) \rfloor$) is stored row-major as $S \in \mathbb{R}^{d_k \times d_v}$ (transpose of the simplified paper layout $d_v \times d_k$).
   - Exact single-step transition:
     $$S_t = A_t S_{t-1} + B_t,\quad A_t = \alpha_t (I_{d_k} - \beta_t k_t k_t^\top),\quad B_t = \beta_t k_t v_t^\top,\quad o_t = S_t^\top q_t$$
     with $q_t = d_k^{-1/2}\operatorname{L2Norm}(q_{\text{conv},t})$, $k_t = \operatorname{L2Norm}(k_{\text{conv},t})$, $\beta_t = \sigma(b_t)$, $\alpha_t = \exp(-\exp(a_{\log})\operatorname{softplus}(a_t + \text{dt\_bias}))$, preceded by depthwise causal conv1d ($k=4$) + SiLU, followed by Gated RMSNorm $\operatorname{RMSNorm}(o_t, w_{\text{norm}}) \odot \operatorname{SiLU}(z_t)$.
   - Chronological composition in left-multiplication convention: $(A_a, B_a) \star (A_b, B_b) = (A_b A_a,\ A_b B_a + B_b)$.
2. **PHOTON Convention P vs Native Autoregressive Indexing:**
   - Native Qwen3.8 at step $p \in [0, T-2]$ consumes token $t_p$ at RoPE position $p$ and predicts $t_{p+1}$.
   - PHOTON `forward(tokens[0..T])` evaluates `dec[0]` on `tokens[0..T-2]` and writes predictions to `logits[1..T-1]`; `logits[0]` is prefix-0's unconditioned prediction of $t_0$.
   - Standard PHOTON `dec[0]` prepends $R_1$ prefix slots (`pos_offset = R_1` for token RoPE) and truncates past tokens to `local_swa_window`. Gate G1 identity parity therefore requires an explicit `identity_bypass` compatibility route (`R_1` prefix masked out, token RoPE offset = `0`, full causal window).

## 4. Staged Experiment Gates

| Gate | Target | Acceptance Criterion |
|---|---|---|
| G0 | Native BF16 reference | Deterministic CPU/Metal parity verified on synthetic + live `Qwen3.5-0.8B` & `Qwen3.8-27B` |
| G1 | Lossless identity hierarchy | `[1,1]` + `identity_bypass` + original layer order matches native Qwen3.8 logits (`rel_l2 <= 1e-5` FP32) |
| G2 | Exact GDN transition lifting | Sequential vs dense $(A_c, B_c)$ vs Compact-WY vs hierarchical scan agree on end states, intermediate outputs, and conv state (`rel_l2 <= 1e-5` FP32); coarse action fitting benchmarked |
| G3 | Exact hierarchical attention | All-refined one-softmax matches native attention (`rel_l2 <= 1e-5` FP32); unequal-size merge exact; moment/selective-refine/sparse ablations & full memory accounting |
| G4 | Operator-preserving WSP compiler | Explicit commutation error $\mathcal{E}_{\text{comm}}$, linear kernel-inclusion loss, local linearization, weighted prior-centered ridge with held-out $\lambda$ selection & fallback, compression sweep `[1,1]→[2,1]→[2,2]→[4,2]→[4,4]` |
| G5 | Genuine HierGen | Strict future-token non-leakage, causal bottom-up/top-down rollout, held-out PPL/KL/top-1/top-5 vs native |
| G6 | RecGen compilation | Closed-form bottleneck alignment targeting $\mathcal{C}^{(L)}(\widehat X^{(L-1)}) \approx \mathcal{C}^{(L)}(X^{(L-1)})$, zero lower-encoder decode calls, forced & free-running drift vs HierGen |
| G7 | Native optimized export | RFRT v1 FP32 & HINT8-PC round-trip, provenance manifest, latency/memory benchmarks |

## 5. Research References & Supported Scope

- **[R1]** Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, ACL 2026 (§§2.1–2.3, App. A–B). Normative architecture, chunk causality, HierGen, and RecGen; uses next-token + recursive consistency training (does not prove gradient-free conversion).
- **[R2]** Fujitsu Press Release (Dec 4, 2026), *Fujitsu accelerates transformer-based LLMs up to 10x...*. Reports converted Laguna S 2.1 (118B) and Inkling 2 Small (594B) benchmarks on 4×B300 GPUs; proprietary conversion recipe undisclosed.
- **[R3]** S. Okamoto, Fujitsu Technology Update 2026 (Dec 9, 2026, slide 6). Motivates exact fine-level retrieval ("Particle · read exactly") with shared normalization ("One softmax"); independent hypothesis here.
- **[R4]** Yang et al., *Gated Delta Networks*, arXiv:2412.06464. Recurrent/chunkwise GDN and UT/WY state update algebra.
- **[R5]** Li et al., *WeightCode*, arXiv:2611.25476. Forward-only weight-edit programs; does not demonstrate whole-model PHOTON conversion.
- **[R6]** Hu et al., *Exploring Weight-Space Programming*, arXiv:2611.09382. Gradient-free weight edits on Qwen3.5-0.8B/9B, including reliability limits.
- **[R7]** Ok & Lee, *Weight-Space Programming Doesn't Need Transformers*, arXiv:2611.22055. Small/task-specific WSP architecture freedom.
- **[R8]** Zhang et al., *LoLCATs*, arXiv:2410.10254. Layerwise operator-replacement evaluation principle (its own method uses gradient LoRA training, not used here).
- **[R9]** Refract repository at `45411d9185639475f4484611fa91a935e4c2c718`.
