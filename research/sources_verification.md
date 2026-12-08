# Verification Source Provenance Metadata (V1–V4)

- **Task ID:** `G0-VERIFY`
- **Owner:** `photon-verify` (Independent Verification & Clean-Room Specification Auditor)
- **Access Date:** `2026-12-08`
- **Clean-Room Scope:** Authorized inspection of V1–V4 is restricted exclusively to `photon-verify`. Zero V1–V4 repositories were cloned into `/Users/sebastian/Developer/refract`, zero V3 source code was inspected, zero V2 source code was inspected, and zero V4 weights were downloaded.

## 1. Source Registry

| Source ID | Type | Canonical URL | Pinned Revision / Commit SHA | Last Upstream Push / Modified | Availability (2026-12-08) | Verified License | Inspection Scope & Boundary |
|---|---|---|---|---|---|---|---|
| **V1** | Unofficial PHOTON reproduction (GitHub) | `https://github.com/arumada-5u/verify-photon` (and `docs/photon_framework_design.md`) | `fdcd225a98d04b58d7f2802f790c1b44d7c84417` (`refs/heads/main`, commit date `2026-08-26T13:59:47Z`) | `2026-08-27T13:22:35Z` | Public, accessible (HTTP 200) | **MIT License** (`SPDX: MIT`, Copyright (c) 2026 verify-photon contributors; covers repo code only, not PHOTON paper) | Read-only HTTP API/raw inspection of metadata, `LICENSE`, `README.md`, `docs/photon_framework_design.md`, 1.2B manifest, legacy quality summary, parameter & causality test specifications, commit metadata. Distilled into sanitized abstract findings only. |
| **V2** | Unofficial PHOTON experiment (GitHub) | `https://github.com/Chiytako/photon-experiment` | `971d080ac8f8fd6ec1ce27a79db28644a7e3e889` (`refs/heads/main`, commit date `2026-07-10T04:04:40Z`) | `2026-07-10T04:12:28Z` | Public, accessible (HTTP 200) | **None / Unspecified** (`license: null` in GitHub API; no `LICENSE` file in repository tree → All Rights Reserved by default) | Read-only HTTP API/raw inspection of repo metadata, recursive tree listing (to confirm absence of license file), `README.md`, and 3 public commit messages ONLY. **Zero source code files (`.py`/`.sh`) inspected.** |
| **V3** | Experimental conversion/runtime (GitHub) | `https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` | `efd1df053737df94b5e3160e5e486eada078c938` (`refs/heads/main`) | `2026-12-08T07:43:10Z` | Public, accessible (HTTP 200) | **PHOTON Rebuilt Noncommercial No-Fee License 1.2** (`SPDX: NOASSERTION`, Copyright (c) 2026 kiyo2010; custom restrictive license) | **STOPPED AT LICENSE AUDIT.** Inspected repo metadata, main ref SHA, `LICENSE`, and `README.md` ONLY. **Zero source code, converter, runtime, or build files inspected or downloaded.** |
| **V4** | Third-party packaged weights (Hugging Face) | `https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON` | `c305031e8c39d60571055dec1a78128ebb2d6533` (HF repo SHA) | `2026-12-07T06:44:51Z` | Public, ungated, accessible (`private: false`, `gated: false`, storage ~35.29 GB) | **None / Unspecified on HF card** (`cardData` has no `license` field; links to V3 noncommercial runtime and third-party base model `isichan-ai/Inkling-2-Mini-Unlock-GGUF`) | **METADATA / CARD / LICENSE AUDIT ONLY.** Inspected HF model API JSON, `README.md`, and `SHA256SUMS` ONLY. **Zero weight files (`.photon`) downloaded or inspected.** |

## 2. Detailed License & Artifact Checksum Notes

### V1 — `arumada-5u/verify-photon`
- **License file:** `LICENSE` at `fdcd225a98d04b58d7f2802f790c1b44d7c84417` (blob SHA `c2f318aecbcfa424e10e07d0c51f068112c2c87e`, 1,083 bytes).
- **Terms:** Standard MIT License covering repository code only; explicitly disclaims affiliation with or endorsement by Fujitsu and excludes rights held by the PHOTON paper authors.
- **Refract policy:** Despite permissive MIT licensing, Refract enforces strict clean-room isolation for all PHOTON-specific code (Mandate §4). Zero V1 code, comments, or identifiers may enter Refract.

### V2 — `Chiytako/photon-experiment`
- **License file:** Absent (verified across full recursive git tree at `971d080ac8f8fd6ec1ce27a79db28644a7e3e889`; GitHub API returns `"license": null`).
- **Terms:** Default copyright (All Rights Reserved). No redistribution, modification, or derivative-code grant exists.
- **Refract policy:** Do NOT inspect V2 source code or derive any implementation from it. Only public README failure-mode analysis and public commit-log summaries were reviewed for abstract mathematical verification.

### V3 — `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`
- **License file:** `LICENSE` at `efd1df053737df94b5e3160e5e486eada078c938` (`PHOTON Rebuilt Noncommercial No-Fee License 1.2`, Copyright (c) 2026 kiyo2010).
- **Key restrictive clauses verified directly in `LICENSE`:**
  - **§2–§4 (Noncommercial & No-Fee Restriction):** Permits use, copying, modification, and redistribution strictly for noncommercial purposes; prohibits any use directed toward commercial advantage or monetary compensation, including commercial product development, commercially oriented R&D, paid software/APIs/services, and internal use supporting commercial operations.
  - **§5 (Sticky Derivative Restriction):** Any redistribution or derivative version must retain the full license text and cannot remove or weaken the noncommercial and no-fee restrictions.
  - **§6–§7 (Third-Party & IP Reservation):** Reserves all rights not expressly granted; grants no patent or trademark rights; notes external dependencies (`llama.cpp`, model weights) retain their own terms.
  - **README publication note:** States that Dr. Yuma Ichikawa (Fujitsu AI Research Institute) granted permission to publish this unofficial reconstruction strictly for noncommercial, no-fee use only.
- **Refract policy:** **HARD STOP.** Incompatible with clean-room, permissive, or general-purpose development. Zero V3 code was inspected; V3 code and weights must NEVER be inspected by implementation agents or incorporated into Refract.

### V4 — `Kiyo1130/Inkling2-mini-unlock-PHOTON`
- **Repository files listed in HF API (`c305031e8c39d60571055dec1a78128ebb2d6533`):** `.gitattributes`, `Inkling2-mini-unlock-PHOTON.photon` (~35.29 GB total repo storage), `README.md`, `SHA256SUMS`.
- **Recorded upstream artifact digest (from `SHA256SUMS`, unverified locally because weight download is prohibited):**
  - `c22cad7d2218b2842ac0fda60468b59d281d0527fe50f9e3ffcd63bec9eef2f3  Inkling2-mini-unlock-PHOTON.photon`
- **License & provenance status:** No license declared in Hugging Face metadata or model card. Card describes a third-party container combining quantized `isichan-ai/Inkling-2-Mini-Unlock-GGUF` (`UD-Q4_K_XL`, `inkling2_loop` architecture) with calibrated step-112 hierarchy sidecar weights for V3's runtime (`shino-engine` + `llama.cpp`). Note card prose refers to "This private repository" despite public HF visibility (`private: false`).
- **Refract policy:** **DO NOT DOWNLOAD OR INCORPORATE.** Unlicensed third-party container tied to V3's noncommercial runtime and an external quantized base model; provides zero evidence of official Fujitsu PHOTON compatibility or native PHOTON weight layout.

## 3. Acquisition Commands & Unsuccessful / Restricted Actions Log

- **Read-only HTTP metadata & raw file fetches executed (all sandboxed, zero `gh`, zero `sudo`, zero HTTPS git remotes, zero clones into repo):**
  - `curl -sS -i https://api.github.com/repos/arumada-5u/verify-photon`
  - `curl -sS https://api.github.com/repos/Chiytako/photon-experiment`
  - `curl -sS https://api.github.com/repos/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`
  - `curl -sS https://huggingface.co/api/models/Kiyo1130/Inkling2-mini-unlock-PHOTON`
  - `curl -sS https://api.github.com/repos/arumada-5u/verify-photon/commits/main`
  - `curl -sS https://api.github.com/repos/Chiytako/photon-experiment/git/ref/heads/main`
  - `curl -sS https://api.github.com/repos/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/git/ref/heads/main`
  - `curl -sS https://raw.githubusercontent.com/arumada-5u/verify-photon/fdcd225a98d04b58d7f2802f790c1b44d7c84417/LICENSE`
  - `curl -sS https://raw.githubusercontent.com/arumada-5u/verify-photon/fdcd225a98d04b58d7f2802f790c1b44d7c84417/README.md`
  - `curl -sS https://raw.githubusercontent.com/arumada-5u/verify-photon/fdcd225a98d04b58d7f2802f790c1b44d7c84417/docs/photon_framework_design.md` (saved to isolated agent scratch outside repo)
  - `curl -sS https://raw.githubusercontent.com/arumada-5u/verify-photon/fdcd225a98d04b58d7f2802f790c1b44d7c84417/training/configs/paper1200m.yaml`
  - `curl -sS https://raw.githubusercontent.com/arumada-5u/verify-photon/fdcd225a98d04b58d7f2802f790c1b44d7c84417/results/legacy-tiny-quality/README.md`
  - `curl -sS https://raw.githubusercontent.com/arumada-5u/verify-photon/fdcd225a98d04b58d7f2802f790c1b44d7c84417/tests/test_paper_params.py` (saved to isolated agent scratch outside repo)
  - `curl -sS https://raw.githubusercontent.com/arumada-5u/verify-photon/fdcd225a98d04b58d7f2802f790c1b44d7c84417/tests/test_causality.py` (saved to isolated agent scratch outside repo)
  - `curl -sS "https://api.github.com/repos/arumada-5u/verify-photon/git/trees/fdcd225a98d04b58d7f2802f790c1b44d7c84417?recursive=1"`
  - `curl -sS "https://api.github.com/repos/Chiytako/photon-experiment/git/trees/971d080ac8f8fd6ec1ce27a79db28644a7e3e889?recursive=1"`
  - `curl -sS https://raw.githubusercontent.com/Chiytako/photon-experiment/971d080ac8f8fd6ec1ce27a79db28644a7e3e889/README.md`
  - `curl -sS "https://api.github.com/repos/Chiytako/photon-experiment/commits?per_page=30"`
  - `curl -sS https://raw.githubusercontent.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/efd1df053737df94b5e3160e5e486eada078c938/LICENSE`
  - `curl -sS https://raw.githubusercontent.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/efd1df053737df94b5e3160e5e486eada078c938/README.md`
  - `curl -sS https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/raw/c305031e8c39d60571055dec1a78128ebb2d6533/README.md`
  - `curl -sS https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/raw/c305031e8c39d60571055dec1a78128ebb2d6533/SHA256SUMS`
- **Unsuccessful / intentionally skipped actions:**
  - Initial web search for `arumada-5u/verify-photon` returned no web-indexed hits; direct GitHub API access confirmed the repository is public and accessible.
  - V2 source code files: intentionally NOT fetched due to absent license (`license: null`).
  - V3 source code files: intentionally NOT fetched due to restrictive `PHOTON Rebuilt Noncommercial No-Fee License 1.2`.
  - V4 `.photon` weight blob: intentionally NOT downloaded per mandate and license audit boundary.
