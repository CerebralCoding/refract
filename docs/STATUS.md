# Refract Project Status

Last updated: 2026-12-08
Current Gate: **Wave 4 — `G4-PARITY` AUDITED PASS (Ready to Land); `G5-TRAIN` In Progress** (G3 landed & pushed at `63291a6`, 54/54 tests pass)
Parallel Track: **C1 — Conversion Design (COMPLETE — Landed at `5179614`)**

## 1. Gate G0 & Track C0 Task Table

| Task ID | Owner | Status | Audit Status | Owned Deliverables | Evidence / Notes |
|---|---|---|---|---|---|
| `G0-GATE` | `gate-reviewer` | Done | **PASS** | [PLAN.md](PLAN.md), [STATUS.md](STATUS.md), [sources.lock.md](../research/sources.lock.md) | All 5 G0/C0 tasks independently audited; 4 defects caught & verified fixed in `G0-SPEC`; consolidated `sources.lock.md` & `STATUS.md` complete |
| `G0-SPEC` | `paper-spec` | Done | **PASS** (after #15/#16 fixes) | [PHOTON_SPEC.md](PHOTON_SPEC.md), [PAPER_DISCREPANCIES.md](../research/PAPER_DISCREPANCIES.md), [sources_paper.md](../research/sources_paper.md) | Audited #14 → 4 defects + 2 guards fixed in #16 & re-verified: exact 600M/900M/1.2B + 5 tiny config param counts, Table 18 Candidate A resolved, Appendix A.1 masks, Convention-P parity, Eager vs App. B.2 Def. B.2 HierGen separation, RecGen $L\ge 3$/partial-prompt buffers, exact RMSNorm fixed-point G3 fixture |
| `G0-MOTE` | `mote-ref` | Done | **PASS** | [MOTE_REFERENCE.md](MOTE_REFERENCE.md), [sources_mote.md](../research/sources_mote.md) | Audited #11: pinned SHA `2495ed5729c65e553203e9fd2a26523a4d11a739`, full LICENSE/NOTICE audit (caught missing upstream `LICENSE-APACHE-2.0`), all 8 Mandate §5 rows mapped, general infra vs Qwen4 separated, zero Mote code in repo |
| `G0-VERIFY` | `photon-verify` | Done | **PASS** | [VERIFICATION.md](../research/VERIFICATION.md), [EXPOSURE_LOG.md](../research/EXPOSURE_LOG.md), [sources_verification.md](../research/sources_verification.md) | Audited #10: strict clean-room sanitization verified (zero V1–V4 code/comments/identifiers), V3 noncommercial license hard-stop & V2 unlicensed source hard-stop honored, V4 metadata-only, FM-01..FM-10 cross-checked against `PHOTON_SPEC.md` |
| `C0-CONV` | `conv-research` | Done | **PASS** | [CONVERSION.md](../research/CONVERSION.md), [sources_conversion.md](../research/sources_conversion.md) | Audited #12: P4 vendor claims strictly tagged unverified, anti-bot gate on `global.fujitsu` honored (not bypassed), comprehensive negative search log (GH/HF/arXiv/patents), falsifiable Refract hypotheses H1–H6, Apache-2.0 tiny dense baseline (`SmolLM2-135M`) selected, zero V3/core-spec contamination |
| `G0-INFRA` | `infra-metal` | Done | **PASS** | [build.zig](../build.zig), [build.zig.zon](../build.zig.zon), [README.md](../README.md), `src/core/**`, `src/metal/**`, [probe.metal](../kernels/probe.metal), `tests/**`, [TENSOR_ABI.md](TENSOR_ABI.md) | Audited #13: independently verified `zig build` (MSL 4.1), `zig build test -Dmetal-std=metal4.0 --summary all` (10/10 pass live on Apple M5 Max), `zig build run -- probe` (`PASS`, 0.0 error on vec_add/dot, exact driver residency tracking), verified git hooks & zero Mote imports |

## 2. Gate G1 & Track C1 Task Table (Landed at `b8870c1`)

| Task ID | Owner | Workspace | Status | Audit Status | Owned Deliverables | Evidence / Notes |
|---|---|---|---|---|---|---|
| `G1-ORACLE` | `cpu-oracle` | Landed (`1f7207f`) | Done | **PASS** | `src/photon/**`, `src/reference/**`, `tests/oracle_test.zig` | Audited #25 & landed #29 (`b8870c1`, unified 29/29 pass on Apple M5 Max) |
| `G1-MODELIO` | `model-io` | Landed (`b8870c1`) | Done | **PASS** | `docs/CHECKPOINT_SCHEMA.md`, `src/model/**`, `tests/model_io_test.zig` | Audited #26 & landed #29 (`b8870c1`, unified 29/29 pass on Apple M5 Max) |
| `C1-PROTO` | `conv-research` | Landed (`5179614`) | Done | **PASS** | [CONVERSION_DESIGN.md](../research/CONVERSION_DESIGN.md) | Audited #24 & landed #29 (`5179614`) |

## 3. Gate G2, G3 & G4-KERNELS Task Table (Wave 3)

| Task ID | Owner | Workspace | Status | Audit Status | Owned Deliverables | Evidence / Notes |
|---|---|---|---|---|---|---|
| `G2-HIER` | `gen-cpu` | Landed (`a10a78b`) | Done | **PASS** | `src/generation/**`, `tests/hiergen_test.zig` | Audited #33 & landed #38 (`a10a78b`, unified 40/40 pass on Apple M5 Max) |
| `G3-REC` | `gen-cpu` | Landed (`63291a6`) | Done | **PASS** | `src/generation/recgen.zig`, `tests/recgen_test.zig` | Audited #43, landed & pushed #47 (`63291a6`, unified 54/54 pass on Apple M5 Max) |
| `G4-KERNELS` | `metal-kernels` | Landed (`dd71ad8`) | Done | **PASS** | `kernels/photon_ops.metal`, `src/metal/photon_kernels.zig`, `build.zig`, `tests/kernels_test.zig` | Audited #37, landed #41 (`dd71ad8`, unified 47/47 pass on Apple M5 Max), pushed to `origin` (#44) |

## 4. Gate G4-PARITY & Gate G5 Task Table (Wave 4 — In Progress)

| Task ID | Owner | Workspace | Status | Audit Status | Owned Deliverables | Evidence / Notes |
|---|---|---|---|---|---|---|
| `G4-PARITY` | `metal-runtime` | `share` (`70d5da1c`) | Done | **PASS** | `src/metal/photon_weights.zig`, `src/metal/photon_runtime.zig`, `src/metal/mod.zig`, `tests/metal_parity_test.zig` | Audited #51: independently ran `zig fmt --check`, `zig build` (MSL 4.1 & 4.0), and `zig build test --summary all` (**60/60 pass** live on Apple M5 Max, 21s, MaxRSS 209M, zero leaks); verified residency split & observable driver drop, batched 1-CB prefill/step, `<=1e-4` parity across 120 rollouts + intermediate trace + `RFRT` v1 + interleaved isolation, `0` lower-encoder dispatches in RecGen, clean-room hygiene |
| `G5-TRAIN` | `train-research` | `share` (from `63291a6`) | In Progress | Pending | `src/training/**`, `tests/training_test.zig`, `research/TRAINING.md`, `build.zig` (`train` step) | Assigned #49: Pure-Zig FP32 autograd, matched Vanilla/Block baselines, consistency `alpha` sweep, `RFRT` v1 learned checkpoint & coherent generation |

## 5. Subsequent Phases Overview

| Phase | Name | Status | Gate Dependency |
|---|---|---|---|
| G1 | Mathematical Baseline (CPU Oracle & Model IO) | **Landed (`b8870c1`, 29/29 pass)** | `G0-GATE` PASS (`495c805`) |
| G2 | HierGen CPU Reference | **Landed (`a10a78b`, 40/40 pass)** | G1 landed (`b8870c1`) |
| G3 | RecGen CPU Reference | **Landed & Pushed (`63291a6`, 54/54 pass)** | G2 landed (`a10a78b`) |
| G4 | Metal Kernels & End-to-End Parity | **`G4-KERNELS` Landed (`dd71ad8`); `G4-PARITY` Audited PASS (Ready to Land)** | G3 + `G4-KERNELS` landed |
| G5 | Learned Model | **`G5-TRAIN` In Progress** | G3 landed (`63291a6`) |
| G6 | Performance & Concurrency | Planned | G4 & G5 pass |
| G7 | Packaging & Release | Planned | G6 pass |
| C1–C3 | Conversion Design, Experiments & Eval | **C1 Landed (`5179614`); C2 Ready** | `C1-PROTO` + `G1-MODELIO` landed |

## 6. Verification Evidence Log

- **`G4-PARITY` audit (PASS, 2026-12-08):** Independently audited commit `70d5da1ca10c42d39eb2a53bba31f0e80564c188` on `swarm-metal-runtime-61a5fa31` (base `63291a6`, `5 files, +4507 lines`, human author, zero AI attribution, strict owned-file scope). Verified `zig fmt --check src tests` (exit 0), `zig build` (MSL 4.1, exit 0), `zig build -Dmetal-std=metal4.0` (exit 0), and `zig build test --summary all` (unsandboxed on Apple M5 Max: **60/60 tests passed**, `21s`, `MaxRSS: 209M`, `live_buffer_count == 0`). Independently verified `MetalPhotonWeights` residency split (`lower_encoder_group` vs `core_decode_group`), physical Metal buffer release + live `[MTLDevice currentAllocatedSize]` drop (`driver_after < driver_before`), `error.LowerEncodersReleased` enforcement, batched 1-CB prefill/decode execution (`gpu_ns > 0`), CPU-vs-Metal parity (`<=1e-4`, 100% identical greedy tokens & `GenerationCounters` across 120 rollouts + intermediate `ForwardTrace` + `8*B+3` long-horizon + `RFRT` v1 direct upload + interleaved session isolation), `0` post-prefill lower-encoder dispatches in `.rec_gen`, active `no-claude-attribution-message` hook, and clean-room hygiene (`rg` 0 matches).
- **Gate G3 landed & pushed (`fa94468`, `63291a6`, 2026-12-08):** Unified `main` verified with `zig build` and `zig build test --summary all` (**54/54 tests pass** live on Apple M5 Max); pushed `main` to SSH `origin` (`git@github.com:CerebralCoding/refract.git`).

- **Gate G4-KERNELS landed & pushed (`698ff1f`, `dd71ad8`, 2026-12-08):** Unified `main` verified with `zig build` (MSL 4.1 & 4.0) and `zig build test --summary all` (**47/47 tests pass** live on Apple M5 Max, `7s`, `MaxRSS: 141M`); pushed `main` to SSH `origin` (`git@github.com:CerebralCoding/refract.git`).
- **`G3-REC` audit (PASS, 2026-12-08):** Independently audited commit `9d164ada8d95252c6862b774ff946fa9050c54bd` on `swarm-gen-cpu-6c346916` (`8 files, +1978 / -156`, human author, zero AI attribution, untouched `src/metal/**`/`kernels/**`/`build.zig`). Verified `zig build` (exit 0, sandboxed) and `zig build test --summary all` (unsandboxed on Apple M5 Max: **47/47 tests passed**, `13s`, `MaxRSS: 149M`, zero leaks), verified Theorem B.6 exact-consistency (`<=1e-5` on `L=2` & `L=3`), first-meta-context bit-identity vs `.hier_gen_meta`, quantified drift on non-consistent weights, physical lower-encoder KV+weight release (`0` bytes + bit-identical post-release decode), explicit `LowerEncodersReleased` / `fallback_reencode_count`, `>=10*B` cache scaling, `L=1` guards, and clean-room hygiene (`rg` 0 matches).
- **Gate G2 landed on `main` (`e39dba2`, `a10a78b`, 2026-12-08):** Unified `main` verified with `zig build` (exit 0) and `zig build test --summary all` (**40/40 tests pass** live on Apple M5 Max, `6s`, zero leaks).
- **`G4-KERNELS` audit (PASS, 2026-12-08):** Independently audited commit `af428520f585409c899feb7695f48a84fbe28529` on `swarm-metal-kernels-8bb75169` (`6 files, +3144 lines`, human author, zero AI attribution). Verified `zig build` (MSL 4.1, `-fno-fast-math`, exit 0), `zig build -Dmetal-std=metal4.0` (exit 0), `zig build test --summary all` (unsandboxed on Apple M5 Max: **36/36 tests passed**, `3s`, `MaxRSS: 101M`, zero buffer leaks), verified all 12 independently authored MSL FP32 kernels, strict NaN future-KV causality, tiled `simdgroup_float8x8` bounds safety, single-CB 16/32-dispatch Transformer block parity (`<=1e-4`), and clean-room hygiene (`rg` 0 matches).
- **Gate G1 & Track C1 landed on `main` (`5179614`, `1f7207f`, `b8870c1`, 2026-12-08):** Unified `main` verified with `zig build` (exit 0), `zig build test --summary all` (**29/29 tests pass** live on Apple M5 Max, zero leaks), and `zig build run -- probe` (`PASS`).
- **`G2-HIER` audit (PASS, 2026-12-08):** Independently audited commit `8bb050e2884b00f78fd479ac9f43f5e4559b684e` on `swarm-gen-cpu-6c346916` (`9 files, +2959 lines`, human author, zero AI attribution, untouched `src/metal/**`/`kernels/**`/`build.zig`). Verified `zig build` (exit 0, sandboxed) and `zig build test --summary all` (unsandboxed on Apple M5 Max: **40/40 tests passed**, `6s`, `MaxRSS: 96M`, zero leaks), verified Convention-P cached-vs-uncached parity (`<=1e-5` across `L=1..3` & nonuniform chunks), exact `floor(T/C_{<=l})` encoder invocation counts, bounded `dec_kv <= R_l+C_l-1`, `cancel()` KV release, `.hier_gen_meta`, `.rec_gen` explicit `UnsupportedMode`, `weights_io` RFRT v1 bridge, and zero Mote/V1–V4 references.

- **Gate G0 commit (`495c805`, 2026-12-08):** Clean initial commit on `main` (39 files, 6,086 insertions, verified active attribution hooks, zero push).
- **`C1-PROTO` audit (PASS, 2026-12-08):** Independently verified [CONVERSION_DESIGN.md](../research/CONVERSION_DESIGN.md) exact integer parameter totals (`SmolPHOTON-L2-U7`: `165,485,952`, `L2-U8`: `179,646,336`, `L1-U15`: `170,570,304`, `L2-CH`: `172,566,144`; RecGen resident `133,626,816`), BF16 KV math (`180.00 -> 13.18 -> 2.68 MiB` at $T=8192$), 5-arm FLOP-matched protocol, permissive dataset SHAs/licenses, strict offline-to-runtime isolation, and zero core-spec contamination.
- **`G1-ORACLE` audit (PASS, 2026-12-08):** Independently audited commit `2d916898f3edafd07cafd67537bf22aff89eb618` on `swarm-cpu-oracle-b65dc3b5` (`12 files, +3149 lines`, human author, zero AI attribution). Verified `zig build` (exit 0, sandboxed) and `zig build test --summary all` (unsandboxed on Apple M5 Max: **19/19 tests passed**, `1s`, `MaxRSS: 48M`, zero leaks), verified all SPEC §2–§8 contracts (param counts, arbitrary `T`/`L`, causality, local isolation, FM-03 top-down wiring, §8.4 fixed-point `<1e-6`, token-only PPL & pad-invariant `L_rec`, clean-room hygiene).
- **`G1-MODELIO` audit (PASS, 2026-12-08):** Independently audited commit `a8ad78940aa696aee28bc97a42acd89230461cbf` on `swarm-model-io-409ea008` (`9 files, +3309 lines`, human author, zero AI attribution). Verified `zig build` (exit 0, sandboxed) and `zig build test --summary all` (unsandboxed on Apple M5 Max: **20/20 tests passed**, `142ms`, `MaxRSS: 37M`, zero leaks), verified `RFRT` v1 binary schema, 64B alignment, constant-time SHA-256, GGUF/plain-Transformer anti-spoofing, overflow/overlap/truncation/corruption rejection, `ByteTokenizer`/`TableTokenizer`, and 1-to-1 tensor naming/shape parity with `G1-ORACLE` & `PHOTON_SPEC.md`.

- **Initial repository state (2026-12-08):** New repository on branch `main` (no commits yet; only `docs/MANDATE.md` present at start).
- **`G0-VERIFY` audit (PASS, 2026-12-08):** Audited [VERIFICATION.md](../research/VERIFICATION.md), [EXPOSURE_LOG.md](../research/EXPOSURE_LOG.md), and [sources_verification.md](../research/sources_verification.md). Verified zero V1–V4 code/comment/identifier leakage; V1 (`fdcd225a98d04b58d7f2802f790c1b44d7c84417`, MIT), V2 (`971d080ac8f8fd6ec1ce27a79db28644a7e3e889`, no license — zero source code inspected), V3 (`efd1df053737df94b5e3160e5e486eada078c938`, Noncommercial 1.2 — hard stop after `LICENSE`/`README.md`), V4 (`c305031e8c39d60571055dec1a78128ebb2d6533`, metadata only).
- **`G0-MOTE` audit (PASS, 2026-12-08):** Audited [MOTE_REFERENCE.md](MOTE_REFERENCE.md) and [sources_mote.md](../research/sources_mote.md). Verified pinned SHA `2495ed5729c65e553203e9fd2a26523a4d11a739`, LICENSE/NOTICE audit (MIT + mixed MIT/Apache-2.0 third-party notices + missing upstream `LICENSE-APACHE-2.0`), zero Mote code imported into repo, all 8 Mandate §5 rows mapped, general Apple Silicon infra separated from Qwen4-35B-A3B machinery.
- **`C0-CONV` audit (PASS, 2026-12-08):** Audited [CONVERSION.md](../research/CONVERSION.md) and [sources_conversion.md](../research/sources_conversion.md). Verified strict separation of P4 vendor claims vs Refract hypotheses (H1–H6), negative search log across GitHub/HF/arXiv/patents, anti-bot gate compliance, zero V3/V4 inspection, Apache-2.0 tiny dense baseline (`SmolLM2-135M`) with Apple M5 Max feasibility, and 5-arm evaluation/negative-result protocol.
- **`G0-INFRA` audit (PASS, 2026-12-08):** Independently executed and verified:
  - `zig build` (sandboxed, exit 0, MSL 4.1 via `xcrun --toolchain Metal metal`)
  - `zig build test -Dmetal-std=metal4.0 --summary all` (unsandboxed for GPU, exit 0, **10/10 tests passed** live on Apple M5 Max in 94ms)
  - `zig build run -- probe` (unsandboxed for GPU, exit 0, `self_test_status: PASS`, `vec_add_f32 max_abs_err=0.000e0`, `dot_2stage_f32 abs_err=0.000e0`, `private_blit verified=true`, `driver_current_allocated_bytes 458752 -> 1294336 -> 458752`, `live_buffers=0`)
  - `git hook list prepare-commit-msg` / `commit-msg` (`no-claude-attribution-message`) and `reference-transaction` (`no-claude-attribution-transaction`)
  - `rg -i "mote|ddalcu|gguf|mlx-serve|omlx|llama\.cpp" src kernels tests build.zig build.zig.zon` (0 matches — zero Mote code leakage)
  - Metal 4 / MSL 4.1 capability audit verified in [TENSOR_ABI.md](TENSOR_ABI.md) (`MTLGPUFamilyMetal4=true`, `MTL4CommandQueue=true`, `MTL4Compiler=true`, `MTLTensor=true`, `MTLTensorAttachments=true`, `supports_bfloat16=true`).
- **`G0-SPEC` audit (PASS after revisions, 2026-12-08):** Independently verified digit-by-digit parameter counts for 600M (`646,399,104`), 900M (`907,162,368`), 1.2B (`1,229,531,520`), and all 5 tiny configs (`48,032` / `95,680` / `94,080` / `72,704` / `13,376`), Table 18 Candidate A (`7,376,640` each), Appendix A.1 masks, and Tables 2 & 4 benchmark cross-check. Cross-checked against sanitized `research/VERIFICATION.md` FM-01..FM-10, identified 4 defects + 2 edge-case guards (#15), verified all fixes in #16 across [PHOTON_SPEC.md](PHOTON_SPEC.md) and [PAPER_DISCREPANCIES.md](../research/PAPER_DISCREPANCIES.md).
- **`G0-GATE` consolidation (2026-12-08):** Consolidated all 4 `research/sources_*.md` logs into authoritative [sources.lock.md](../research/sources.lock.md) and finalized [PLAN.md](PLAN.md) & [STATUS.md](STATUS.md).

## 7. Active Blockers

- **None blocking Wave 4 (`G4-PARITY` & `G5-TRAIN`).**
- *(Non-blocking external note)*: Direct HTTP retrieval of `global.fujitsu` P3/P4 pages is gated by Vercel Security Checkpoint / HTTP 429 (not bypassed); if verbatim press-release footnotes beyond Mandate §14 + search-indexed coverage are ever needed, the human owner may supply them directly.

## 8. Owner-Decision Queue

| # | Decision Item | Status | Recommendation / Options |
|---|---|---|---|
| 1 | **Zig & Metal/MSL toolchain pin** | **Resolved & Verified (Board #8 & #9)** | Zig `0.17.1` verified installed; latest SDK Metal/MSL verified as **Metal 4 / MSL 4.1 (`-std=metal4.1`)** on Xcode `27.2` (`-std=metal4.0` also verified). Keep Metal 3+ command submission + MSL 4.1 shaders for `G0`/`G4` parity; evaluate `MTL4CommandQueue`/`MTLTensor` in `G4+`/`G6`. |
| 2 | **Table 18 (1.2B) converter ambiguity** | **Resolved Mathematically (No Blocker)** | Candidate A (`in=1920, out=1920, R=2`, `7,376,640` params each, exact Table 18 total `1,229,531,520`) is uniquely forced by stack shapes and exact `numel()` sums (`9728/2432` proved to be draft LaTeX typos). Confirm only if owner wishes to deviate. |
| 3 | **macOS deployment target** | **Optional Owner Confirmation** | Host is macOS `27.2.1` (Apple M5 Max, Xcode `27.2`). Confirm whether to keep default native host target (`macOS 27.2+`) or explicitly pin a lower deployment target (e.g., `macOS 26.0+` for Metal 4 / M1–M4 compatibility) in `build.zig`. |
| 4 | **Licensing / external material boundaries** | **Audited (No Blocker)** | Zero third-party code or weights imported; V3 (Noncommercial 1.2), V2 (All Rights Reserved), V4 (unlicensed weights), and Mote (`E1`, mixed MIT/Apache-2.0 with missing upstream `LICENSE-APACHE-2.0`) strictly kept out of Refract. |
| 5 | **C0/G0 `PHOTON_SPEC.md` default choices (`chunker_type=rmsnorm_linear`, `start_latent_mode=learned`, normative `.hier_gen` eager schedule)** | **Info / Sign-Off** | All three are configurable in the schema (`pos_linear`/`linear`, `zeros`, optional `.hier_gen_meta`) and verified against P1; proceed to Gate G1 unless owner prefers different defaults. |
