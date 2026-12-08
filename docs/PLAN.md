# Refract Execution Plan & Task DAG

Status: Gate G7 Complete — Research Prototype (`v0.1.0-prototype`, 73/73 tests pass on Apple M5 Max)
Mandate: [MANDATE.md](MANDATE.md)
Last updated: 2026-12-08

## 1. Task DAG (G0–G7 and C0–C3)

Core architecture and runtime work progresses strictly through gates **G0 → G7**. Conversion research (**C0 → C3**) runs in parallel and never blocks or contaminates the native PHOTON baseline.

```mermaid
flowchart TD
    subgraph G0 ["G0: Research & Contracts"]
        G0_GATE["G0-GATE: Plan, Status, Sources Lock, Gate Audit"]
        G0_SPEC["G0-SPEC: PHOTON Spec & Discrepancies"]
        G0_MOTE["G0-MOTE: Mote Engineering Reference"]
        G0_VERIFY["G0-VERIFY: Sanitized Verification & Exposure Log"]
        G0_INFRA["G0-INFRA: Toolchain, Tensor ABI, Metal Probe"]
    end

    subgraph G1 ["G1: Mathematical Baseline"]
        G1_ORACLE["G1-ORACLE: Tiny FP32 Zig CPU Oracle & Golden Traces"]
        G1_MODELIO["G1-MODELIO: Versioned Checkpoint Schema & Validation"]
    end

    subgraph G2 ["G2: HierGen CPU Reference"]
        G2_HIER["G2-HIER: HierGen Prefill, Partial Chunks, Cache Parity"]
    end

    subgraph G3 ["G3: RecGen CPU Reference"]
        G3_REC["G3-REC: RecGen Mode, Exact-Consistency & Drift Tests"]
    end

    subgraph G4 ["G4: Metal Parity"]
        G4_KERNELS["G4-KERNELS: Custom Metal Compute & Attention Kernels"]
        G4_PARITY["G4-PARITY: End-to-End CPU/Metal Parity (HierGen & RecGen)"]
    end

    subgraph G5 ["G5: Learned Model"]
        G5_TRAIN["G5-TRAIN: Tiny Learned Checkpoint & Matched Baseline"]
    end

    subgraph G6 ["G6: Performance & Concurrency"]
        G6_PERF["G6-PERF: Profiling, Kernel Fusion, Multi-Session Scheduler"]
    end

    subgraph G7 ["G7: Packaging & Release"]
        G7_PKG["G7-PKG: Standalone arm64 CLI, Notices, Repro Bundle"]
    end

    subgraph Conv ["Parallel Conversion Track (C0–C3)"]
        C0_CONV["C0-CONV: Evidence Matrix & Falsifiable Hypotheses"]
        C1_PROTO["C1-PROTO: Hypothesis Design & Tiny Dense Baseline"]
        C2_EXP["C2-EXP: Zero-Init vs Distilled/Trained Experiments"]
        C3_EVAL["C3-EVAL: Quality, Drift & Throughput Evaluation"]
    end

    G0_SPEC --> G0_GATE
    G0_MOTE --> G0_GATE
    G0_VERIFY --> G0_GATE
    G0_INFRA --> G0_GATE
    C0_CONV --> G0_GATE

    G0_GATE --> G1_ORACLE
    G0_GATE --> G1_MODELIO
    G1_ORACLE --> G2_HIER
    G1_MODELIO --> G2_HIER
    G2_HIER --> G3_REC

    G1_ORACLE --> G4_KERNELS
    G0_INFRA --> G4_KERNELS
    G3_REC --> G4_PARITY
    G4_KERNELS --> G4_PARITY

    G3_REC --> G5_TRAIN
    G1_MODELIO --> G5_TRAIN
    G4_PARITY --> G5_TRAIN

    G4_PARITY --> G6_PERF
    G5_TRAIN --> G6_PERF
    G6_PERF --> G7_PKG

    C0_CONV --> C1_PROTO
    G0_SPEC --> C1_PROTO
    C1_PROTO --> C2_EXP
    G1_MODELIO --> C2_EXP
    C2_EXP --> C3_EVAL
```

## 2. Ownership Matrix

### Gate G0 & Track C0 (Active)

| Task ID | Owner / Role | Allowed Inputs | Owned Files | Dependencies | Acceptance Gate / Tests |
|---|---|---|---|---|---|
| `G0-GATE` | `gate-reviewer` (Gate Auditor) | `docs/MANDATE.md`, repo files, P1–P4, sanitized `research/VERIFICATION.md`, Mote ref docs (**NO V1–V4 source**) | `docs/PLAN.md`, `docs/STATUS.md`, `research/sources.lock.md` | All G0 & C0 tasks for final lock/sign-off | Independent verification of all 5 G0/C0 deliverables; consolidated `sources.lock.md`; updated `STATUS.md` |
| `G0-SPEC` | `paper-spec` (Paper/Spec Lead) | P1 (normative), P2, P3, P4, Block Transformer, MEGABYTE, H-Net (**NO V1–V4, NO E1**) | `docs/PHOTON_SPEC.md`, `research/PAPER_DISCREPANCIES.md`, `research/sources_paper.md` | None | Independent audit of Appendix A masks, chunk boundaries, HierGen/RecGen schedules, Theorem B.6, exact 600M/900M/1.2B param arithmetic, Table 18 resolution, cross-check vs sanitized `VERIFICATION.md` |
| `G0-MOTE` | `mote-ref` (Mote Analyst) | E1 (`ddalcu/mote`) read-only (**NO V1–V4; NO code copy into repo**) | `docs/MOTE_REFERENCE.md`, `research/sources_mote.md` | None | Pinned commit SHA verified; full LICENSE/NOTICE audit; zero Mote code in repo; all 8 Mandate §5 rows mapped; general infra vs Qwen machinery separated |
| `G0-VERIFY` | `photon-verify` (Clean-Room Verifier) | V1–V4 (**ONLY agent permitted**; verify V3 license before inspection; NO weight/code import) | `research/VERIFICATION.md`, `research/EXPOSURE_LOG.md`, `research/sources_verification.md` | None | Zero code/comment/fragment leakage from V1–V4; V3 license honored; complete exposure register; abstract behavioural failure modes & test vectors |
| `G0-INFRA` | `infra-metal` (Toolchain & Metal Infra) | `docs/MANDATE.md`, Apple Metal/Foundation SDK (**NO V1–V4, NO Mote code import**) | `.gitignore`, `build.zig`, `build.zig.zon`, `README.md`, `src/main.zig`, `src/core/**`, `src/metal/**`, `kernels/probe.metal`, `tests/**`, `docs/TENSOR_ABI.md` | None (parallel with research) | Independent `zig build`, `zig build test`, `zig build run -- probe` pass on Apple Silicon; overflow/alignment tests pass; zero Mote imports; git hook audit complete |
| `C0-CONV` | `conv-research` (Conversion Lead) | P1–P4, public papers/patents/models, adjacent work (**NO V3 code, NO unvalidated weights**) | `research/CONVERSION.md`, `research/sources_conversion.md` | None (parallel track) | Vendor claims vs Refract hypotheses strictly separated; negative searches logged; permissive tiny dense baseline proposed; zero core-spec contamination |

### Gates G1–G7 & Tracks C1–C3 (Planned)

| Task ID | Role | Allowed Inputs | Target Scope | Dependencies | Acceptance Gate / Tests |
|---|---|---|---|---|---|
| `G1-ORACLE` | CPU Oracle / Arch Impl | `docs/PHOTON_SPEC.md`, `docs/TENSOR_ABI.md`, sanitized `research/VERIFICATION.md` (**NO V1–V4**) | `src/photon/**`, `src/reference/**`, `tests/oracle/**` | `G0-GATE` | Tiny FP32 Zig CPU forward pass; arbitrary depth L=1,2,3 + nonuniform chunks; causality perturbation; local isolation; boundary-1/0/+1; exact param counts; deterministic synthetic golden traces |
| `G1-MODELIO` | Model IO Engineer | `docs/PHOTON_SPEC.md`, `docs/TENSOR_ABI.md` | `src/model/**`, `docs/CHECKPOINT_SCHEMA.md`, `tests/model_io/**` | `G0-GATE` | Versioned manifest + tensor validation; tokenizer interface; rejects missing/malformed tensors, overflow, wrong dims, non-PHOTON metadata spoofing |
| `G2-HIER` | Generation Engineer | Approved G1 oracle, `docs/PHOTON_SPEC.md` | `src/generation/prefill.zig`, `src/generation/hiergen.zig`, `src/generation/session.zig`, `tests/hiergen/**` | `G1-ORACLE`, `G1-MODELIO` | Partial chunk handling; chunk rollover; EOS mid-chunk; reset/cancel; cached vs uncached parity; deterministic sampling; encoder-invocation counters |
| `G3-REC` | Generation Engineer | Approved G2 HierGen, `docs/PHOTON_SPEC.md` (App. B) | `src/generation/recgen.zig`, `tests/recgen/**` | `G2-HIER` | Independent RecGen path; exact-consistency synthetic fixture parity; measured divergence on non-consistent weights; zero unintended encoder calls post-prefill; encoder release lifecycle |
| `G4-KERNELS` | GPU Kernels Engineer | `docs/TENSOR_ABI.md`, `docs/MOTE_REFERENCE.md`, G1 oracle | `kernels/**`, `src/metal/**`, `tests/kernels/**` | `G0-INFRA`, `G1-ORACLE` | Custom Metal ops (matmul/matvec, norms, RoPE, local attention, chunker/converter); per-op CPU/Metal numerical parity with dtype-justified tolerances |
| `G4-PARITY` | Runtime / Verifier | `G3-REC`, `G4-KERNELS` | `src/photon/**`, `src/generation/**`, `tests/parity/**` | `G3-REC`, `G4-KERNELS` | End-to-end CPU vs Metal parity for HierGen and RecGen on Apple Silicon; bounded local caches; persistent coarse state; no external runtime dependency |
| `G5-TRAIN` | Training Research | `docs/PHOTON_SPEC.md`, `G1-MODELIO`, `G4-PARITY` | Isolated offline experiment tooling + `research/TRAINING.md`, fixtures/checkpoints | `G3-REC`, `G1-MODELIO`, `G4-PARITY` | Overfit sanity check; tiny learned checkpoint vs matched Transformer/Block baseline; token-only NLL/PPL; RecGen drift reported independently; coherent generation |
| `G6-PERF` | Performance & Scheduler | `G4-PARITY`, `G5-TRAIN` | `src/scheduler/**`, `kernels/**`, `benchmarks/**` | `G4-PARITY`, `G5-TRAIN` | Profile-driven optimization; multi-session concurrent scheduling & isolation; memory scaling by level; reproducible raw benchmark traces (Mandate §13 matrix) |
| `G7-PKG` | Release / Reviewer | `G6-PERF` | `build.zig`, `src/main.zig`, `README.md`, `NOTICE`/`LICENSE`, `docs/**` | `G6-PERF` | Reproducible arm64 build; standalone `refract` CLI; full test matrix green; provenance/license audit; honest limitations & prototype/release classification |
| `C1-PROTO` | Conversion Research | `research/CONVERSION.md`, `docs/PHOTON_SPEC.md` | `research/CONVERSION_DESIGN.md` | `C0-CONV`, `G0-SPEC` | Concrete falsifiable protocol on a tiny permissively licensed dense model; matched compute/quality baselines |
| `C2-EXP` | Conversion Research | `C1-PROTO`, `G1-MODELIO` | Isolated offline conversion experiments + raw logs | `C1-PROTO`, `G1-MODELIO` | Zero-training init vs calibrated/distilled vs continued-training runs; negative results recorded |
| `C3-EVAL` | Conversion Research | `C2-EXP` | `research/CONVERSION_RESULTS.md` | `C2-EXP` | Quality, drift, and throughput comparison; explicit statement of what is and is not proven |

### G6+ / Quantization & Scale-Up Roadmap (Owner Architectural Note)
- **INT8 Weight Quantization for Apple Silicon M5+ NAX**: High-priority post-G7 optimization track introducing **`i8` per-channel / group-quantized weights** targeting Apple Silicon M5+ Neural Accelerators (**NAX**, `MTLGPUFamilyApple10`) via Metal 4 **`MetalPerformancePrimitives`**, alongside the `SmolLM2-135M` (`C2`–`C3`) conversion experiments and larger-model scale-up work.

## 3. Clean-Room & Provenance Enforcement Rules

### Toolchain & Target Pin (Owner Decisions, Board #8, #9 & MACOS26-PIN)
- **Zig target**: Pinned to **Zig `0.17.1`** (verified installed at `/opt/homebrew/Cellar/zig/0.17.1/bin/zig`; enforced in `build.zig.zon`).
- **Platform & deployment target**: Pinned to **macOS `26.0+` `arm64` / Apple Silicon** (`default_target` `os_version_min = 26.0.0`, Mach-O `LC_BUILD_VERSION minos 26.0`, ObjC/Metal `-mmacosx-version-min=26.0`; targets `< 26.0` or non-`aarch64-macos` rejected in `build.zig`; verified live on Apple M5 Max host running macOS `27.2.1`).
- **Metal / MSL target**: Compiled via `xcrun --toolchain Metal metal` (Xcode `27.2` / `MacOSX.sdk` `27.2` / Metal Toolchain `32023.922.4`). Default is **MSL 4.0 (`-std=metal4.0`, AIR 2.8, `platform_version macos 26.0.0`)** on `macOS 26.x` targets so embedded `.metallib` archives genuinely load on `macOS 26.0+`; **MSL 4.1 (`-std=metal4.1`, AIR 2.9, `MTLLanguageVersion4_1`, requires `macOS 27.0+`)** is the automatic default when targeting `macOS 27.0+` (`-Dtarget=aarch64-macos.27.0`) and remains supported via `-Dmetal-std=metal4.1`. Live Apple M5 Max probe confirms `MTLGPUFamilyApple10`, `MTLGPUFamilyMetal3=true`, `MTLGPUFamilyMetal4=true`, `MTL4CommandQueue=true`, `MTL4Compiler=true`, `MTLTensor=true`, `MTLTensorAttachments=true`, `supports_bfloat16=true`, `gpu_timestamp_frequency_hz=24000000`.
- **Metal API strategy (`G0` vs `G4+`)**: Keep `G0` and initial `G4` correctness parity on standard Metal 3+ command submission (`MTLCommandQueue`/`MTLComputeCommandEncoder`) with offline-compiled MSL 4.0/4.1 shaders for clean cross-generation Apple Silicon compatibility (`Apple7..Apple10`) and direct `GPUStartTime`/`GPUEndTime` timing; evaluate Metal 4 (`MTL4CommandQueue`/`MTL4CommandAllocator`/`MTLTensor`) selectively in `G4+`/`G6` once profiling justifies it (see [TENSOR_ABI.md](TENSOR_ABI.md)).

### Clean-Room & Provenance Rules

1. **Strict Role Isolation**:
   - Only `photon-verify` (verification role) may inspect unofficial PHOTON repositories V1–V4.
   - Implementation, specification (`paper-spec`), infrastructure (`infra-metal`), Mote analysis (`mote-ref`), conversion (`conv-research`), and gate auditing (`gate-reviewer`) agents must **never** read V1–V4 source trees.
   - `photon-verify` outputs (`research/VERIFICATION.md`) must be strictly sanitized: abstract mathematical/behavioural invariants, failure modes, and black-box test vectors only — zero copied code, distinctive comments, variable names, or translated fragments.
   - Every exposure is logged in `research/EXPOSURE_LOG.md`. If accidental cross-contamination occurs, record it immediately and do not claim clean-room status for affected modules.

2. **Mote Engineering Blueprint Boundary**:
   - E1 (`ddalcu/mote`) is an architectural reference only. Default to independently written code in Refract.
   - Zero Mote files, submodules, scripts, or verbatim shaders may be imported into this repository. Any proposed literal reuse requires explicit owner approval, LICENSE/NOTICE audit, and explicit attribution (marked as reuse, not clean-room).

3. **Licensing & Third-Party Material**:
   - Never add, alter, or remove project licenses, copyright notices, or third-party dependencies without explicit owner authorization.
   - Verify V3 license at its pinned revision before any inspection; respect noncommercial/restricted terms strictly.

4. **Source Provenance Lock**:
   - All consulted primary papers, announcements, repos, and searches (including negative searches) are consolidated in `research/sources.lock.md` with access dates, pinned SHAs/revisions, hashes, and licenses.
   - Never fabricate citations, weights, benchmark figures, or test results. Synthetic weights must be labeled explicitly as fixtures.

5. **Repository & Commit Hygiene**:
   - Production runtime is Zig + Metal on macOS arm64 only (no CUDA, Vulkan, x86, MLX, PyTorch, llama.cpp runtime dependencies; no Python/JS/shell helper scripts added to repo).
   - Git remotes must use SSH only. Before any commit, verify `no-claude-attribution-message` and `no-claude-attribution-transaction` hooks are active via `git hook list`. Never add AI attribution to commits.

## 4. ADR Process for Interface Changes

Any change to a cross-module or cross-phase interface requires an Architecture Decision Record (`docs/adr/ADR-NNNN-<slug>.md`) before implementation edits land:

- **Triggers**: Changes to `docs/PHOTON_SPEC.md` tensor/indexing contracts, `docs/TENSOR_ABI.md` structs/ownership rules, checkpoint schema (`G1-MODELIO`), generation trace/session contracts (`G2`/`G3`), Metal profiling/buffer APIs, or repository layout changes.
- **Required ADR sections**: Context & trigger, decision, alternatives considered, mathematical/compatibility impact, affected modules & dependent owners, migration/verification plan.
- **Workflow**:
  1. Author drafts the ADR and flags all dependent task owners on the message board (or via coordinator).
  2. `gate-reviewer` (or designated independent reviewer) verifies consistency with `docs/MANDATE.md` and `docs/PHOTON_SPEC.md`.
  3. Material owner decisions (licensing, budget, scope changes, irreconcilable paper ambiguities, deployment target/toolchain pins) escalate to `@coordinator` for user approval before freezing.
  4. Once approved, dependent owners acknowledge and update against the frozen interface.

## 5. Gate Passage & Handoff Protocol

Every task handoff must include all Mandate §9 fields:
1. Task ID
2. Source IDs & pinned revisions/SHAs
3. Changed/created files
4. Decisions & assumptions
5. Exact commands executed
6. Test outcomes & raw artifact/output paths
7. Unresolved issues / blockers
8. Downstream impact

A task is **not complete** until an independent reviewer (`gate-reviewer` for G0) reproduces verification commands/checks, confirms clean-room/provenance compliance, and records evidence in `docs/STATUS.md`. Defects are routed back to the owning worker (`@<worker-name>`); reviewers do not silently patch another worker's deliverable.
