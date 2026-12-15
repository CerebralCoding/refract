# REFRACT Analytical PHOTON Conversion — Phase II Specification (`exp/wsp`)

- **Branch:** `exp/wsp`
- **Phase I base commit:** `45411d9185639475f4484611fa91a935e4c2c718`
- **Phase II starting SHA:** `a5ea1278d9f2e6d2e816f948bb8ec6ee32595307`
- **Review / Start Date:** 2026-12-14
- **Hardware:** Apple M5 Max (`Apple10`, Metal 4, `supports_bfloat16=true`, `107.52 GiB` GPU working set, `80.64 GiB` max buffer, 128 GiB UMA, macOS 26.0+)
- **Toolchain:** Native Zig `0.17.1` + Metal 4 (`metal4.0`, `-Doptimize=ReleaseFast`), zero Python/PyTorch/MLX dependencies
- **Research Constraint:** Strictly gradient-free operator compilation (forward-only activations, algebraic composition, SVD/QR/Cholesky, prior-centered ridge regression, finite-difference local linearization, deterministic validation-based selection). Zero backpropagation, AdamW, LoRA training, or student-logit distillation.
- **Machine-Readable Ledger:** `docs/experiments/wsp/phase2_ledger.jsonl` (Phase I `SPEC.md`, `REPORT.md`, and `ledger.jsonl` preserved unmodified)

---

## 1. Immutable Source Checkpoints & Phase I Quality Controls (P2-G0)

Verified local hashes at Phase II start (`a5ea1278d9f2e6d2e816f948bb8ec6ee32595307`):

| Artifact | Path | Verification Hash (SHA-256) | Notes |
|---|---|---|---|
| **Qwen3.5-0.8B config** | `zig-out/hf-cache/Qwen3.5-0.8B/config.json` | `b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204` | 24L (18 GDN + 6 Full), `D=1024`, `d_ff=3584` |
| **Qwen3.5-0.8B tokenizer** | `zig-out/hf-cache/Qwen3.5-0.8B/tokenizer.json` | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` | `V=248320` |
| **Qwen3.5-0.8B shard 1/1** | `zig-out/hf-cache/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | Immutable BF16 source |
| **Qwen3.8-27B config** | `zig-out/hf-cache/Qwen3.8-27B/config.json` | `191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab` | 64L (48 GDN + 16 Full), `D=5120`, `d_ff=17408` |
| **Qwen3.8-27B tokenizer** | `zig-out/hf-cache/Qwen3.8-27B/tokenizer.json` | `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` | `V=248320` |
| **Qwen3.8-27B index** | `zig-out/hf-cache/Qwen3.8-27B/model.safetensors.index.json` | `77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df` | 18 shards, immutable BF16 source |
| **Phase I 0.8B control** | `zig-out/models/exp-wsp-qwen35-0.8b-c44-fulldec1-nobos-recgen-hint8pc.rfrt` | RFRT manifest: `323dd811fd8e5dc039b9fcce50878da1b7437180ae5f094214c04d997790e067` / File: `eca51f44528a7a17c0f182ccf55f6a5529bb4b6b2d25d9c2583f906a26ff5a98` | `VALID`, `2.13 GiB`, immutable quality control |
| **Phase I 27B control** | `zig-out/models/exp-wsp-qwen38-27b-c44-fulldec1-nobos-recgen-hint8pc.rfrt` | RFRT manifest: `f307b1dd3a6b186cd4b54bc5c4fb992328219b16737f2cee6a55f093d0aaf5b7` / File: `874e0ebf3ae057e1f9b512e16def24d3388600194aa4f7a05a936c2278a1c39e` | `VALID`, `37.10 GiB`, immutable quality control |
| **Native 0.8B HINT8** | `zig-out/models/qwen35-0.8b-hint8.rfrt` | RFRT manifest: `c67f9f93497bb8009a5bae475c8fad13cbcfc05b99e1382c1350eb44de250d4c` | `VALID`, native quantized control |
| **Native 27B HINT8** | `zig-out/models/qwen38-27b-official-hint8.rfrt` | Verified at runtime via `refract inspect` | Native quantized control |

---

## 2. Disjoint 3-Way Corpus Partitions (P2-G1)

All Phase II runs strictly separate calibration, validation, and final test partitions with zero file or token overlap, preserving document boundaries where applicable and recording exact SHA-256 hashes of every split's token stream:

1. **Calibration (`train`):** `zig-out/hf-cache/wikitext2-full/train_0000.json` .. `train_5900.json` — forward activation collection and analytical ridge/SVD fitting ONLY.
2. **Validation (`val_dev`):** `zig-out/hf-cache/wikitext2-full/val_0000.json` .. `val_0400.json` — hyperparameter selection ($\lambda$, rank, layer selection, recall budget, RecGen acceptance/rejection).
3. **Final Test (`val_test`):** `zig-out/hf-cache/wikitext2-full/val_0500.json` .. `val_0900.json` — strictly untouched until final candidate configurations are frozen.
4. **Long-Context / Independent Domain Confirmation (`fineweb_long`):** `zig-out/hf-cache/fineweb-edu-qwen38/` — long-context (`T = 4096, 16384, 32768`) evaluation and multi-needle / distractor stress tests.

Target parity contract: for every window `win[0..T-1]`, both native Qwen (`p = 0..T-2` predicting `win[p+1]`) and PHOTON Convention P (`p = 1..T-1` predicting `win[p]`) score **identical** `T - 1` next-token targets. Exact equality `native_targets == candidate_targets` is asserted in code and logged per run.

---

## 3. Staged Phase II Gates (`P2-G0` – `P2-G8`)

Status labels distinguish: `IMPLEMENTED`, `SYNTHETIC_PASS`, `REAL_OPERATOR_PASS`, `RUNTIME_INTEGRATED`, `MODEL_PASS`, `MIXED`, `FAIL`, `BLOCKED`.

| Gate | Priority | Milestone | Required Evidence |
|---|---|---|---|
| **P2-G0** | P0 | Reproducible Phase I controls | Immutable source & full-dec1 hashes verified; exact target-count parity; clean 3-way split hashes |
| **P2-G1** | P0 | Correct evaluation & hierarchy ablation | Disjoint cal/val/test (`> 10K` tokens), per-window CI, streamed KL/top-k, `K ∈ {0,1,4,16,32}` × `T ∈ {512,4096,16384,32768}`, zero-prefix controls, multi-needle past `W` with `eligible > K` |
| **P2-G2** | P0 | Actual forced-token RecGen & drift | `MetalSession.stepForcedToken()` + CPU oracle: forced RecGen NLL/PPL, same-history per-block `D_g = KL(HierGen || RecGen)`, `e_g` bottleneck drift over `64, 256, 1024, 4096` tokens, `0` lower-encoder decode dispatches, closed-loop post-edit verification |
| **P2-G3** | P1 | Real nonlinear macro-block compilation | Pretrained 0.8B & 27B activation targets; raw deletion vs SwiGLU `w_down` residual compilation vs sequential graph-propagated healing; commutation error + end-to-end validation PPL/KL |
| **P2-G4** | P1 | GDN lifting integration & richer predictors | Window-boundary SSM reset fixed; matched per-head naive baselines across layers/heads; `d_z ∈ {8,16,32,64,128,256}` & feature ablations; autonomous closed-loop rollouts; real CPU/Metal Compact-WY runtime parity & latency |
| **P2-G5** | P1 | Reduced fine-resolution backbone | Real serialized 0.8B & 27B candidates with strictly fewer token-rate `dec[1]` layers (`dec1 < N`), verified end-to-end quality/compute/memory Pareto frontier in HierGen & RecGen |
| **P2-G6** | P2 | Metal one-softmax coarse background | Opt-in 4-region Metal kernel (`pref + recall + SWA ring + disjoint coarse background`) with runtime counters, all-refined parity (`rel_l2 <= 1e-5`), zero double-counting, matched-budget ablations & full UMA memory accounting |
| **P2-G7** | P2 | RFRT export & runtime profiling | Round-trip validation, separated BF16 vs HINT8-PC fidelity, dispatch/UMA profiling, quality-matched short & long-context benchmarks |
| **P2-G8** | P2/P3 | Final confirmation | Frozen candidates evaluated once on untouched `val_test` + `fineweb_long` + capability suite (multi-needle, math, code, IFEval, factual) + honest native/full-dec1 comparison |
