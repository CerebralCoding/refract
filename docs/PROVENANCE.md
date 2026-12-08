# Refract Provenance, Clean-Room Attestation & Licensing Status

Version: `0.1.0-prototype` (Research Prototype)  
Snapshot Date: `2026-12-08`

## 1. Independent Authorship & Clean-Room Attestation

All source code, Metal shaders, build configuration, tests, benchmarks, and engineering specifications in this repository (`build.zig`, `build.zig.zon`, `src/**`, `kernels/**`, `tests/**`, `benchmarks/**`, `docs/**`) were authored independently from scratch for Refract under the clean-room protocol in [MANDATE.md](MANDATE.md) (§4) and [PLAN.md](PLAN.md) (§3):

- **Strict role isolation:** Only the quarantined verification role (`photon-verify`, Task `G0-VERIFY`) inspected unofficial PHOTON repositories (`V1`–`V4`) under pre-inspection license gates, producing strictly sanitized abstract behavioural discrepancy briefs ([VERIFICATION.md](../research/VERIFICATION.md)) with zero copied code, comments, identifiers, or translated fragments. `photon-verify` was prohibited from authoring any specification, infrastructure, runtime, kernel, training, or CLI code in Gates G1–G7.
- **Zero exposure of implementation roles:** Every specification, infrastructure, CPU oracle, Model IO, generation, Metal kernel, Metal runtime, training, scheduler, CLI, and gate-audit role operated strictly inside the clean-room partition with zero access to `V1`–`V4` source trees (see full register in [EXPOSURE_LOG.md](../research/EXPOSURE_LOG.md)).
- **Explicit non-incorporation:**
  - **Zero code, shaders, scripts, or submodules imported from Mote (`E1`, `ddalcu/mote`).** Mote was consulted read-only at pinned SHA `2495ed5729c65e553203e9fd2a26523a4d11a739` solely as an Apple Silicon architectural reference ([MOTE_REFERENCE.md](MOTE_REFERENCE.md)). Note that Mote's upstream repository contains mixed MIT and Apache-2.0 third-party components and was missing its referenced `LICENSE-APACHE-2.0` file at the pinned revision; Refract imports zero files or code from it.
  - **Zero code or weights imported from `V1`–`V4`.** In particular, `V3` (`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`) was halted at its custom noncommercial license (`PHOTON Rebuilt Noncommercial No-Fee License 1.2`), `V2` (`Chiytako/photon-experiment`) had no license and zero source inspection, and `V4` (`Kiyo1130/Inkling2-mini-unlock-PHOTON`) had zero weights downloaded.
- **No external inference runtimes or non-Zig helper scripts:** The production engine and CLI depend solely on Zig `0.17.1` standard library and native macOS system frameworks (`Metal.framework`, `Foundation.framework`, `libobjc`, `libSystem`). No CUDA, Vulkan, x86 backend, MLX, PyTorch, `llama.cpp`, Python, JavaScript, or shell runtime dependencies exist in the repository.

## 2. Research Corpus & Citations

Complete URLs, access dates, pinned SHAs, SHA-256 digests, licenses, and negative search records are maintained in [sources.lock.md](../research/sources.lock.md). Primary normative and comparative sources:

- **P1 (Normative architectural baseline):** Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, and Akira Sakai. *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*. ACL 2026 Long Papers, pp. 38365–38383 (`https://aclanthology.org/2026.acl-long.1778/`, CC BY 4.0).
- **P2 (Preprint revisions):** arXiv `2512.20687` v1 (2025-12-22) and v2 (2026-01-08) — reconciled against P1 in [PAPER_DISCREPANCIES.md](../research/PAPER_DISCREPANCIES.md).
- **P3 / P4 (Vendor announcements, non-normative):** Fujitsu June 2026 PHOTON announcement and December 2026 Kozuchi PHOTON press release (vendor-reported results only; not treated as implementation specifications or independently reproduced).
- **Adjacent comparative literature:** Block Transformer (`arXiv:2406.02657`), MEGABYTE (`arXiv:2305.07185`), H-Net (`arXiv:2507.07955`).
- **Training corpus (`src/training/corpus.zig`):** Original self-contained English prose written specifically for Refract's Gate G5 verification suite, carrying zero third-party copyright encumbrance.

## 3. Non-Affiliation & Patent Notice

- Refract is an independent open engineering and research project. It has **no official affiliation with, endorsement by, or compatibility certification from Fujitsu Limited**.
- No claim of patent clearance, freedom to operate, or compatibility with Fujitsu's unpublished conversion process or proprietary weights is made.

## 4. Repository License Policy

Per [PLAN.md](PLAN.md) (§3.3) and repository governance rules, **selecting and adding a repository `LICENSE` file is strictly reserved to the repository owner**. No `LICENSE` file has been generated automatically.
