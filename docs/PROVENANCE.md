# Refract Provenance, Clean-Room Attestation & Licensing Status

Version: `0.6.0-experimental` (Experimental Pre-Release)  
Snapshot Date: `2026-12-29`

## 1. Independent Authorship & Clean-Room Attestation

All source code, Metal shaders, build configuration, tests, benchmarks, and engineering specifications in this repository (`build.zig`, `build.zig.zon`, `src/**`, `kernels/**`, `tests/**`, `benchmarks/**`, `docs/**`) were authored independently from scratch for Refract under the clean-room protocol in [MANDATE.md](MANDATE.md) (§4) and [PLAN.md](PLAN.md) (§3):

- **Strict role isolation:** Only the quarantined verification role (`photon-verify`, Task `G0-VERIFY`) inspected unofficial PHOTON repositories (`V1`–`V4`) under pre-inspection license gates, producing strictly sanitized abstract behavioural discrepancy briefs ([VERIFICATION.md](../research/VERIFICATION.md)) with zero copied code, comments, identifiers, or translated fragments. `photon-verify` was prohibited from authoring any specification, infrastructure, runtime, kernel, training, or CLI code in Gates G1–G7.
- **Zero exposure of implementation roles:** Every specification, infrastructure, CPU oracle, Model IO, generation, Metal kernel, Metal runtime, training, scheduler, CLI, and gate-audit role operated strictly inside the clean-room partition with zero access to `V1`–`V4` source trees (see full register in [EXPOSURE_LOG.md](../research/EXPOSURE_LOG.md)).
- **Explicit non-incorporation & acknowledgements:**
  - **Zero code, shaders, scripts, or submodules imported from engineering references (`E1`–`E4`):** Mote (`E1`, `ddalcu/mote`), Sushi (`E2`, `beamivalice/sushi`), MLX-Serve (`E3`, `ddalcu/mlx-serve`), and TurboNAX (`E4`, `davidtai/turbonax`) were consulted read-only at pinned revisions strictly as architectural and Apple Silicon engineering references (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for author acknowledgements and [MOTE_REFERENCE.md](MOTE_REFERENCE.md) / [sources.lock.md](../research/sources.lock.md) for pinned digests). Refract imports zero files or code from them.
  - **Zero code or weights imported from `V1`–`V4`.** In particular, `V3` (`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`) was halted at its custom noncommercial license (`PHOTON Rebuilt Noncommercial No-Fee License 1.2`), `V2` (`Chiytako/photon-experiment`) had no license and zero source inspection, and `V4` (`Kiyo1130/Inkling2-mini-unlock-PHOTON`) had zero weights downloaded.
- **Architecture scope:** Refract implements five independently authored `RFRT v1` runtime tracks under the same clean-room and zero-dependency rules: canonical ACL 2026 `"photon-hierarchical"` (`src/photon/`, `src/training/`, `src/conversion/`), native `"qwen38-hybrid-photon"` (`src/qwen38/`, lossless dense GDN+Attention default with optional coarse PHOTON), native `"qwen4-moe"` (`src/qwen4/`, pure 8-bit `HINT8-PC` MoE + GDN + QSA + Engram — non-PHOTON), native `"muse-glimmer"` (`src/muse/`, pure 8-bit `HINT8-PC` SWA + Global NoPE + Vision + DFlash-2), and native `"inkling2-loop"` (`src/inkling2/`, hybrid native `NVFP4`/`MXFP8` MoE + `HINT8-PC` dense/vision/drafters + `A8G64` embeddings).
- **No external inference runtimes or non-Zig helper scripts:** The production engine and CLI depend solely on Zig `0.17.1` standard library and native macOS system frameworks (`Metal.framework`, `Foundation.framework`, `ImageIO.framework`, `CoreGraphics.framework`, `CoreFoundation.framework`, `libobjc`, `libSystem`). No CUDA, Vulkan, x86 backend, MLX, PyTorch, `llama.cpp`, Python, JavaScript, or shell runtime dependencies exist in the repository.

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

## 4. Repository License

Refract is licensed under the **Apache License, Version 2.0** (`Copyright 2026 Sebastian Christiansen`), per [LICENSE](../LICENSE) and [NOTICE](../NOTICE).
