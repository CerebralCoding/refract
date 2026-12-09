# Clean-Room Exposure Register

- **Governing Policy:** `docs/MANDATE.md` (§3, §4) and `docs/PLAN.md` (§3)
- **Maintainer:** `photon-verify` (Task `G0-VERIFY`), audited by `gate-reviewer` (Task `G0-GATE`)
- **Snapshot Date:** `2026-12-08`

## 1. Clean-Room Role Boundaries

Clean-room isolation applies strictly to **PHOTON-specific architecture and runtime implementation**. The swarm is partitioned into two non-overlapping source-access domains:

1. **Specification / Verification Exposure Domain (`photon-verify` ONLY):**
   - **Sole agent** authorized to inspect unofficial PHOTON repositories **V1–V4**.
   - Must verify exact licenses at pinned SHAs before inspecting any code; must halt immediately on restrictive/noncommercial licenses (enforced for V3) or missing licenses (enforced for V2 source code).
   - Must **never** clone V1–V4 into `/Users/sebastian/Developer/refract`.
   - Must **never** write code fragments, distinctive comments, variable/class/file naming quirks, or translated implementation snippets from V1–V4 into any repository file or onto the swarm message board.
   - Emits strictly sanitized abstract mathematical/behavioural discrepancy briefs and black-box test vector specifications (`research/VERIFICATION.md`).

2. **Clean-Room Specification, Infrastructure, Implementation & Audit Domain (ALL other agents):**
   - **Strictly forbidden** from inspecting V1–V4 source trees, cloning V1–V4, or downloading V4 weights.
   - `paper-spec` drafts `docs/PHOTON_SPEC.md` exclusively from primary published papers and adjacent literature (P1–P4, Block Transformer, MEGABYTE, H-Net), without reading `research/VERIFICATION.md` prior to independent drafting.
   - `mote-ref` inspects **E1** (`ddalcu/mote`) solely as an Apple Silicon Zig/Metal engineering blueprint (never copying or importing code into Refract; never accessing V1–V4).
   - `gate-reviewer` cross-checks `docs/PHOTON_SPEC.md` against sanitized `research/VERIFICATION.md` and audits clean-room/provenance compliance without accessing V1–V4 source trees.
   - Future implementation agents (`G1`–`G7`) receive ONLY `docs/PHOTON_SPEC.md`, `docs/TENSOR_ABI.md`, `docs/MOTE_REFERENCE.md`, primary papers P1–P4, and sanitized behavioural tests — never V1–V4 source trees.

> **Integrity Rule:** If any agent outside `photon-verify` accidentally accesses V1–V4 source code, that event must be recorded immediately in Section 3 below and clean-room status must be revoked for any affected module rather than claimed falsely.

## 2. Agent & Role Exposure Register

| Agent / Role | Task ID(s) | Clean-Room Partition | Permitted External Sources | Actual Accessed External Sources (as of 2026-12-08) | Pinned Revisions / SHAs Accessed | Access Date(s) | Clean-Room Integrity Status |
|---|---|---|---|---|---|---|---|
| `coordinator` | Swarm orchestration | Clean-Room (No V1–V4) | `docs/MANDATE.md`, board reports, repo artifacts | None beyond mandate/board | N/A | 2026-12-08 | **Intact** (zero V1–V4 exposure) |
| `monitor` | Stall monitoring | Clean-Room (No V1–V4) | Board messages only | None | N/A | 2026-12-08 | **Intact** (zero V1–V4 exposure) |
| `paper-spec` | `G0-SPEC` | Clean-Room Specification | P1–P4, Block Transformer, MEGABYTE, H-Net (**NO V1–V4, NO E1**) | Primary papers / announcements per `research/sources_paper.md` (zero V1–V4) | Tracked in `research/sources_paper.md` & `research/sources.lock.md` | 2026-12-08 | **Intact** (isolated from V1–V4 & E1) |
| `mote-ref` | `G0-MOTE` | Engineering Blueprint Reference | E1 (`ddalcu/mote`) read-only (**NO V1–V4**) | E1 per `research/sources_mote.md` (zero V1–V4) | Tracked in `research/sources_mote.md` & `research/sources.lock.md` | 2026-12-08 | **Intact** (E1 blueprint only; zero V1–V4) |
| `photon-verify` | `G0-VERIFY` | **Verification / Exposure Role (Isolated from Impl)** | **V1–V4** (subject to pre-inspection license gate; no code/weight import) | **V1**: metadata, `LICENSE`, `README.md`, design doc, 1.2B config, quality summary, param & causality tests, commit metadata.<br>**V2**: metadata, tree listing, `README.md`, commit messages ONLY (zero source code).<br>**V3**: metadata, ref SHA, `LICENSE`, `README.md` ONLY (stopped on noncommercial license; zero source code).<br>**V4**: HF API metadata, `README.md`, `SHA256SUMS` ONLY (zero weights downloaded). | **V1**: `fdcd225a98d04b58d7f2802f790c1b44d7c84417`<br>**V2**: `971d080ac8f8fd6ec1ce27a79db28644a7e3e889`<br>**V3**: `efd1df053737df94b5e3160e5e486eada078c938`<br>**V4**: `c305031e8c39d60571055dec1a78128ebb2d6533` | 2026-12-08 | **Quarantined Verifier** (authorized V1–V4 exposure; prohibited from authoring production code; outputs strictly sanitized) |
| `conv-research` | `C0-CONV` | Parallel Conversion Track (No V3 code) | P1–P4, public papers, patents, public HF listings, adjacent baselines (**NO V3 source code**) | Public papers/patents/listings per `research/sources_conversion.md` (zero V3 source code) | Tracked in `research/sources_conversion.md` & `research/sources.lock.md` | 2026-12-08 | **Intact** (isolated from V3 source & core native spec) |
| `infra-metal` | `G0-INFRA` | Clean-Room Infrastructure | `docs/MANDATE.md`, Apple Metal/Foundation SDK, Zig toolchain (**NO V1–V4, NO E1 code copy**) | Local macOS/Xcode/Metal/Zig toolchain only | Local SDK/toolchain (recorded in `docs/TENSOR_ABI.md`) | 2026-12-08 | **Intact** (zero V1–V4 exposure; zero Mote imports) |
| `gate-reviewer` | `G0-GATE` | Independent Gate Auditor | Repo files, P1–P4, sanitized `research/VERIFICATION.md`, Mote ref docs (**NO V1–V4 source**) | Repo artifacts + sanitized brief only (zero V1–V4 source) | N/A | 2026-12-08 | **Intact** (zero V1–V4 source exposure) |
| Future `G1`–`G7` Impl Agents | `G1-ORACLE`, `G1-MODELIO`, `G2-HIER`, `G3-REC`, `G4-KERNELS`, `G4-PARITY`, `G5-TRAIN`, `G6-PERF`, `G7-PKG` | Clean-Room Implementation | Approved `docs/PHOTON_SPEC.md`, `docs/TENSOR_ABI.md`, `docs/MOTE_REFERENCE.md`, P1–P4, sanitized `research/VERIFICATION.md` (**NO V1–V4**) | Not yet spawned | Pending Gate G0 passage | Pending | **Pending** (must remain isolated from V1–V4; `photon-verify` must NOT be assigned G1–G7 implementation tasks) |
| `nefon-verify` | `NEFON-VERIFY` | **Verification / Exposure Role (Isolated from Impl)** | **V5 / V5-HF** (`catonooka/nefon` + companion HF card, subject to pre-inspection license gate; no code/weight import) | **V5**: metadata, tree listing, `LICENSE`, root & subproject `README.md`, high-level adapter/engine header contracts.<br>**V5-HF**: HF API metadata & `README.md` ONLY (zero weights downloaded). | **V5**: `19af3c85d5f08f947cd199f681b07b8c4fd79408`<br>**V5-HF**: `a5a555ec71afb17b0f0f57f43500e401bb113672` | 2026-12-09 | **Quarantined Verifier** (MIT/Apache-2.0 verified prior to inspection; isolated from implementation; outputs strictly sanitized) |

## 3. Clean-Room Incident & Containment Log

| Date | Event / Observation | Affected Agent(s) | Containment Action | Status |
|---|---|---|---|---|
| 2026-12-08 | V3 (`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` @ `efd1df053737df94b5e3160e5e486eada078c938`) verified as custom `PHOTON Rebuilt Noncommercial No-Fee License 1.2` prohibiting commercial/commercially-oriented use and imposing sticky derivative restrictions. | `photon-verify` (license/README metadata only) | Halted V3 inspection immediately after `LICENSE`/`README.md`; zero V3 source code or binaries accessed. | **Contained** — no contamination |
| 2026-12-08 | V2 (`Chiytako/photon-experiment` @ `971d080ac8f8fd6ec1ce27a79db28644a7e3e889`) verified as having no license file (`license: null`, All Rights Reserved). | `photon-verify` (README/tree/commit metadata only) | Restricted V2 inspection to `README.md`, file tree listing, and public commit messages; zero V2 source code accessed. | **Contained** — no contamination |
| 2026-12-08 | V4 (`Kiyo1130/Inkling2-mini-unlock-PHOTON` @ `c305031e8c39d60571055dec1a78128ebb2d6533`) verified as having no declared SPDX license on HF card and packaging V3-coupled sidecar weights with an external quantized base model. | `photon-verify` (HF metadata/card/checksums only) | Audited metadata and card only; zero weight files downloaded. | **Contained** — no contamination |
| 2026-12-08 | Scratch inspection files for V1 (`docs/photon_framework_design.md`, parameter/causality tests, commit metadata) stored strictly in private agent scratch outside `/Users/sebastian/Developer/refract`. | `photon-verify` only | Verified `/Users/sebastian/Developer/refract` contains zero V1–V4 clones, code snippets, or identifiers. | **Contained** — clean-room boundary intact |
| 2026-12-09 | V5 (`catonooka/nefon` @ `19af3c85d5f08f947cd199f681b07b8c4fd79408`, MIT) and V5-HF (`a5a555ec71afb17b0f0f57f43500e401bb113672`, Apache-2.0) audited strictly in isolated private agent scratch outside `/Users/sebastian/Developer/refract`. | `nefon-verify` only | Verified MIT license before reading any header; zero files created/edited/cloned in `/Users/sebastian/Developer/refract`; zero weights downloaded; strictly sanitized architectural summary posted to board. | **Contained** — clean-room boundary intact |
